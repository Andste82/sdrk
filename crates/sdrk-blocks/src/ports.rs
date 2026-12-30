//! Port types: what a [`Block`](crate::Block) reads and writes in one `process` call.
//!
//! A port type is a stream of one sample type ([`StreamElem`]), a pair of streams that advance
//! together ([`Two`]), frames of `f32` values ([`Frame`]), packets ([`Packets`]), a clock
//! stream with packets ([`Clocked`]) or M streams side by side ([`Lanes`]). The types exist only at compile time; a stream block
//! keeps the signature it had before ports were introduced.

use core::mem::{align_of, size_of};

use sdrk_kernels::{C32, CQ15, Q15};
use sdrk_proto::Packet;

use crate::block::FrameMeta;
use crate::describe::PortType;
use crate::error::Result;
use crate::storage::Storage;

pub(crate) mod sealed {
    use super::Ports;
    use crate::error::Result;
    use crate::storage::Storage;

    /// Seals [`StreamElem`](super::StreamElem): only the five sample types implement it.
    pub trait Sealed {}

    /// Seals [`ChainEnd`](super::ChainEnd): stream elements, [`Two`](super::Two) and
    /// [`Frame`](super::Frame) implement it.
    pub trait SealedEnd {}

    /// Seals [`ChainItem`](super::ChainItem) and holds its machinery, which stays private to
    /// the crate: the intermediate buffer(s) of a chain and their views.
    pub trait ChainBufs: Ports {
        /// The buffer(s) that hold `len` items: one buffer for a stream, two for a pair.
        type Bufs<S: Storage>: Send;

        /// Bytes [`ChainBufs::alloc`] takes for `len` items on an empty arena that starts at
        /// an [`ARENA_ALIGN`](crate::ARENA_ALIGN)-aligned address, including the padding
        /// between the buffers of a pair (saturating).
        fn bytes(len: usize) -> usize;

        /// Allocates the buffer(s) of `len` items from `storage`.
        fn alloc<S: Storage>(storage: &mut S, len: usize) -> Result<Self::Bufs<S>>;

        /// Number of items the buffer(s) hold.
        fn capacity<S: Storage>(bufs: &Self::Bufs<S>) -> usize;

        /// Read-only view of the items `start..end`; `None` if the range is out of bounds.
        fn view<S: Storage>(
            bufs: &Self::Bufs<S>,
            start: usize,
            end: usize,
        ) -> Option<Self::Ref<'_>>;

        /// Writable view of the items from `start` to the end; `None` if `start` is out of
        /// bounds.
        fn view_mut_from<S: Storage>(
            bufs: &mut Self::Bufs<S>,
            start: usize,
        ) -> Option<Self::Mut<'_>>;

        /// Moves the items `start..end` to the front (of every buffer, in lockstep); `None` if
        /// the range is out of bounds.
        fn move_to_front<S: Storage>(
            bufs: &mut Self::Bufs<S>,
            start: usize,
            end: usize,
        ) -> Option<()>;
    }
}

/// Moves `s[start..end]` to the front of `s`; `None` if the range is out of bounds.
fn move_front<T: Copy>(s: &mut [T], start: usize, end: usize) -> Option<()> {
    if start > end || end > s.len() {
        return None;
    }
    s.copy_within(start..end, 0);
    Some(())
}

macro_rules! stream_elem {
    ($($ty:ty => $port:ident),* $(,)?) => {$(
        impl sealed::Sealed for $ty {}
        impl StreamElem for $ty {
            const PORT_TYPE: PortType = PortType::$port;
            fn view(samples: &[Self]) -> <Self as Ports>::Ref<'_> {
                samples
            }
            fn view_mut(samples: &mut [Self]) -> <Self as Ports>::Mut<'_> {
                samples
            }
            fn slice(view: <Self as Ports>::Ref<'_>) -> &[Self] {
                view
            }
        }
    )*};
}

/// The element of a stream port. Sealed: implemented for `C32`, `CQ15`, `f32`, `Q15` and `u8`
/// only.
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{PortType, StreamElem};
/// assert_eq!(<C32 as StreamElem>::PORT_TYPE, PortType::C32);
/// assert_eq!(<u8 as StreamElem>::PORT_TYPE, PortType::Raw);
/// ```
///
/// The elements are plain data (`bytemuck::Pod`) with a `Default`, so a chain can allocate
/// intermediate buffers of them. A port type that is not a stream element (a packet port) is
/// rejected where a stream is required:
///
/// ```compile_fail,E0277
/// use sdrk_blocks::{Packets, StreamElem};
/// fn needs_stream<T: StreamElem>() {}
/// needs_stream::<Packets>();
/// ```
pub trait StreamElem: Copy + Send + Default + bytemuck::Pod + 'static + sealed::Sealed {
    /// The port type of the description (`PortType::C32` ...; `PortType::Raw` for `u8`).
    const PORT_TYPE: PortType;

    /// A slice as the read-only port view of this element (the identity; lets generic code
    /// such as `Chain` name the view of a stream).
    fn view(samples: &[Self]) -> <Self as Ports>::Ref<'_>;

    /// A mutable slice as the writable port view of this element (the identity).
    fn view_mut(samples: &mut [Self]) -> <Self as Ports>::Mut<'_>;

    /// The read-only port view of this element as a slice (the identity; the inverse of
    /// [`StreamElem::view`]).
    ///
    /// ```
    /// use sdrk_blocks::StreamElem;
    /// let data = [1.0f32, 2.0];
    /// assert_eq!(<f32 as StreamElem>::slice(<f32 as StreamElem>::view(&data)), &data);
    /// ```
    fn slice(view: <Self as Ports>::Ref<'_>) -> &[Self];
}

stream_elem!(C32 => C32, CQ15 => CQ15, f32 => F32, Q15 => Q15, u8 => Raw);

/// A port type that a [`Chain`](crate::Chain) can pass between its stages: a stream element
/// ([`StreamElem`]) or a pair of streams ([`Two`]) of stream elements. Sealed.
///
/// The chain keeps the intermediate items in buffers from a [`Storage`]: one buffer of
/// `chunk` samples for a stream, two buffers of `chunk` samples for a pair, written and read
/// in lockstep (the rule of [`Two`]).
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{ChainItem, Two};
/// fn passable<T: ChainItem>() {}
/// passable::<C32>();
/// passable::<Two<f32, C32>>();
/// ```
///
/// Frames and packets (which are not stream elements) cannot be passed between the stages of
/// a chain:
///
/// ```compile_fail,E0277
/// use sdrk_blocks::{ChainItem, Frame};
/// fn passable<T: ChainItem>() {}
/// passable::<Frame>();
/// ```
///
/// ```compile_fail,E0277
/// use sdrk_blocks::{ChainItem, Packets};
/// fn passable<T: ChainItem>() {}
/// passable::<Packets>();
/// ```
pub trait ChainItem: Ports + sealed::ChainBufs {}

impl<T: StreamElem> sealed::ChainBufs for T {
    type Bufs<S: Storage> = S::Buf<T>;

    fn bytes(len: usize) -> usize {
        len.saturating_mul(size_of::<T>())
    }
    fn alloc<S: Storage>(storage: &mut S, len: usize) -> Result<Self::Bufs<S>> {
        storage.alloc::<T>(len)
    }
    fn capacity<S: Storage>(bufs: &Self::Bufs<S>) -> usize {
        bufs.as_ref().len()
    }
    fn view<S: Storage>(
        bufs: &Self::Bufs<S>,
        start: usize,
        end: usize,
    ) -> Option<<T as Ports>::Ref<'_>> {
        bufs.as_ref().get(start..end).map(T::view)
    }
    fn view_mut_from<S: Storage>(
        bufs: &mut Self::Bufs<S>,
        start: usize,
    ) -> Option<<T as Ports>::Mut<'_>> {
        bufs.as_mut().get_mut(start..).map(T::view_mut)
    }
    fn move_to_front<S: Storage>(bufs: &mut Self::Bufs<S>, start: usize, end: usize) -> Option<()> {
        move_front(bufs.as_mut(), start, end)
    }
}

impl<T: StreamElem> ChainItem for T {}

/// A port type that may be the input or the output of a [`Chain`](crate::Chain): a stream
/// element ([`StreamElem`]), a pair of streams ([`Two`]) or frames ([`Frame`]). Sealed.
///
/// Packet ports ([`Packets`], [`Clocked`]) are not chain ends: a chain never starts with an
/// encoder or ends with a decoder (the pipeline connects those blocks).
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{ChainEnd, Frame, Two};
/// fn end<T: ChainEnd>() {}
/// end::<C32>();
/// end::<Two<f32, f32>>();
/// end::<Frame>();
/// ```
///
/// ```compile_fail,E0277
/// use sdrk_blocks::{ChainEnd, Packets};
/// fn end<T: ChainEnd>() {}
/// end::<Packets>();
/// ```
pub trait ChainEnd: Ports + sealed::SealedEnd {}

impl<T: StreamElem> sealed::SealedEnd for T {}
impl<T: StreamElem> ChainEnd for T {}
impl<X: StreamElem, Y: StreamElem> sealed::SealedEnd for Two<X, Y> {}
impl<X: StreamElem, Y: StreamElem> ChainEnd for Two<X, Y> {}
impl sealed::SealedEnd for Frame {}
impl ChainEnd for Frame {}

impl<X: StreamElem, Y: StreamElem> sealed::ChainBufs for Two<X, Y> {
    type Bufs<S: Storage> = (S::Buf<X>, S::Buf<Y>);

    fn bytes(len: usize) -> usize {
        let first = len.saturating_mul(size_of::<X>());
        let align = align_of::<Y>();
        let pad = (align - first % align) % align;
        first
            .saturating_add(pad)
            .saturating_add(len.saturating_mul(size_of::<Y>()))
    }
    fn alloc<S: Storage>(storage: &mut S, len: usize) -> Result<Self::Bufs<S>> {
        let x = storage.alloc::<X>(len)?;
        let y = storage.alloc::<Y>(len)?;
        Ok((x, y))
    }
    fn capacity<S: Storage>(bufs: &Self::Bufs<S>) -> usize {
        bufs.0.as_ref().len().min(bufs.1.as_ref().len())
    }
    fn view<S: Storage>(bufs: &Self::Bufs<S>, start: usize, end: usize) -> Option<(&[X], &[Y])> {
        Some((
            bufs.0.as_ref().get(start..end)?,
            bufs.1.as_ref().get(start..end)?,
        ))
    }
    fn view_mut_from<S: Storage>(
        bufs: &mut Self::Bufs<S>,
        start: usize,
    ) -> Option<(&mut [X], &mut [Y])> {
        let (x, y) = bufs;
        Some((x.as_mut().get_mut(start..)?, y.as_mut().get_mut(start..)?))
    }
    fn move_to_front<S: Storage>(bufs: &mut Self::Bufs<S>, start: usize, end: usize) -> Option<()> {
        move_front(bufs.0.as_mut(), start, end)?;
        move_front(bufs.1.as_mut(), start, end)
    }
}

impl<X: StreamElem, Y: StreamElem> ChainItem for Two<X, Y> {}

/// What a block reads and writes in one `process` call.
///
/// A stream element `T` is its own port type: the input is `&[T]`, the output `&mut [T]`.
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{Frame, Ports, Two};
/// assert_eq!(<C32 as Ports>::COUNT, 1);
/// assert_eq!(<Two<f32, f32> as Ports>::COUNT, 2);
/// assert_eq!(<Frame as Ports>::COUNT, 1);
/// // The views of a stream are plain slices.
/// let data = [C32::new(1.0, 0.0)];
/// let view: <C32 as Ports>::Ref<'_> = &data;
/// assert_eq!(view.len(), 1);
/// ```
pub trait Ports: 'static {
    /// Read-only view of the input (or output) data of one call.
    type Ref<'a>: Copy;
    /// Writable view of the output data of one call.
    type Mut<'a>;
    /// Number of ports (1 for a stream, a frame or packets, 2 for [`Two`] and [`Clocked`]).
    const COUNT: usize;

    /// Number of steps a read-only view holds (for [`Two`] the shorter of the two streams, for
    /// [`Clocked`] the clock samples, for [`Frame`] 1 while it holds a frame).
    fn ref_len(view: &Self::Ref<'_>) -> usize;

    /// Number of steps a writable view can still take (a stream: its length; [`Two`]: the
    /// shorter stream; [`Frame`]: 1 while a frame fits, 0 after [`Ports::mut_skip`]).
    fn mut_len(view: &Self::Mut<'_>) -> usize;

    /// The read-only view without its first `n` steps (all streams of [`Two`] together). `n`
    /// beyond the length gives an empty view; a [`Frame`] view with `n >= 1` holds no frame.
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_>;

    /// The writable view without its first `n` steps (all streams of [`Two`] together). `n`
    /// beyond the length gives an empty view; a [`Frame`] view with `n >= 1` has no capacity
    /// left (`mut_len` 0, empty values, `meta` kept).
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_>;

    /// A shorter-lived writable view of the same data; the original is usable again after it.
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a>;
}

fn skip_ref<T>(s: &[T], n: usize) -> &[T] {
    s.get(n..).unwrap_or_default()
}

fn skip_mut<T>(s: &mut [T], n: usize) -> &mut [T] {
    let n = n.min(s.len());
    s.split_at_mut_checked(n)
        .map(|(_, rest)| rest)
        .unwrap_or_default()
}

impl<T: StreamElem> Ports for T {
    type Ref<'a> = &'a [T];
    type Mut<'a> = &'a mut [T];
    const COUNT: usize = 1;

    fn ref_len(view: &Self::Ref<'_>) -> usize {
        view.len()
    }
    fn mut_len(view: &Self::Mut<'_>) -> usize {
        view.len()
    }
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_> {
        skip_ref(view, n)
    }
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_> {
        skip_mut(view, n)
    }
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a> {
        &mut **view
    }
}

/// Two streams that advance together (one sample of each per step).
///
/// Lockstep rule: both input slices of a call have the same length and the block consumes the
/// same number of samples from each (`Progress::consumed` counts pairs). Both output slices
/// have the same length and the block writes the same number of samples to each
/// (`Progress::produced` counts pairs). Unequal input or output lengths are `LengthMismatch`
/// and change nothing.
///
/// ```
/// use sdrk_blocks::{Ports, Two};
/// let re = [1.0f32, 2.0];
/// let im = [3.0f32, 4.0];
/// let input: <Two<f32, f32> as Ports>::Ref<'_> = (&re, &im);
/// assert_eq!(input.0.len(), input.1.len());
/// assert_eq!(<Two<f32, f32> as Ports>::COUNT, 2);
/// ```
pub struct Two<A: StreamElem, B: StreamElem>(core::marker::PhantomData<(A, B)>);

impl<A: StreamElem, B: StreamElem> Ports for Two<A, B> {
    type Ref<'a> = (&'a [A], &'a [B]);
    type Mut<'a> = (&'a mut [A], &'a mut [B]);
    const COUNT: usize = 2;

    fn ref_len(view: &Self::Ref<'_>) -> usize {
        view.0.len().min(view.1.len())
    }
    fn mut_len(view: &Self::Mut<'_>) -> usize {
        view.0.len().min(view.1.len())
    }
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_> {
        (skip_ref(view.0, n), skip_ref(view.1, n))
    }
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_> {
        (skip_mut(view.0, n), skip_mut(view.1, n))
    }
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a> {
        (&mut *view.0, &mut *view.1)
    }
}

/// Frames of `f32` values (spectra, measurements), on an input or an output.
///
/// A frame is one vector of `f32` values with its [`FrameMeta`]; a view holds at most one frame,
/// and `Progress` of a frame port counts frames (0 or 1 per call). The read-only view is a
/// [`FrameIn`], the writable view a [`FrameOut`].
///
/// ```
/// use sdrk_blocks::{Frame, FrameIn, FrameMeta, Ports};
/// assert_eq!(<Frame as Ports>::COUNT, 1);
/// let meta = FrameMeta { first_sample: 0, averaged: 1, exponent: 0 };
/// let frame = FrameIn { values: &[1.0, 2.0], meta };
/// assert_eq!(<Frame as Ports>::ref_len(&frame), 1);
/// assert_eq!(<Frame as Ports>::ref_len(&<Frame as Ports>::ref_skip(frame, 1)), 0);
/// ```
pub struct Frame;

/// The input of a [`Frame`] port in one call: one frame, or none when `values` is empty.
///
/// ```
/// use sdrk_blocks::{FrameIn, FrameMeta};
/// let meta = FrameMeta { first_sample: 4096, averaged: 4, exponent: 0 };
/// let frame = FrameIn { values: &[-60.0, -3.0], meta };
/// assert_eq!(frame.values.len(), 2);
/// assert!(FrameIn::none().values.is_empty());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameIn<'a> {
    /// The values of the frame; empty when the call carries no frame.
    pub values: &'a [f32],
    /// The metadata of the frame (its first input sample, the windows averaged into it).
    pub meta: FrameMeta,
}

impl FrameIn<'_> {
    /// A view without a frame.
    pub const fn none() -> Self {
        FrameIn {
            values: &[],
            meta: FrameMeta {
                first_sample: 0,
                averaged: 0,
                exponent: 0,
            },
        }
    }
}

/// The output of a [`Frame`] port in one call.
///
/// ```
/// use sdrk_blocks::{FrameMeta, FrameOut};
/// let mut values = [0.0f32; 4];
/// let mut meta = None;
/// let out = FrameOut { values: &mut values, meta: &mut meta };
/// out.values.fill(1.0);
/// *out.meta = Some(FrameMeta { first_sample: 0, averaged: 1, exponent: 0 });
/// assert_eq!(values, [1.0; 4]);
/// assert!(meta.is_some());
/// ```
pub struct FrameOut<'a> {
    /// Exactly `Block::frame_len()` values; written when a frame completes.
    pub values: &'a mut [f32],
    /// Set to `Some` when the call completed a frame, left unchanged otherwise (the caller
    /// sets it to `None` before the call).
    pub meta: &'a mut Option<FrameMeta>,
}

impl Ports for Frame {
    type Ref<'a> = FrameIn<'a>;
    type Mut<'a> = FrameOut<'a>;
    const COUNT: usize = 1;

    fn ref_len(view: &Self::Ref<'_>) -> usize {
        usize::from(!view.values.is_empty())
    }
    fn mut_len(view: &Self::Mut<'_>) -> usize {
        usize::from(!view.values.is_empty())
    }
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_> {
        if n == 0 {
            return view;
        }
        FrameIn {
            values: &[],
            meta: view.meta,
        }
    }
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_> {
        if n == 0 {
            return view;
        }
        FrameOut {
            values: Default::default(),
            meta: view.meta,
        }
    }
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a> {
        FrameOut {
            values: &mut *view.values,
            meta: &mut *view.meta,
        }
    }
}

/// Packets ([`Packet`]: bytes with a sample index and flags), one item per packet.
///
/// The views are slices of packets: `Ref = &[Packet]`, `Mut = &mut [Packet]`. `Progress`
/// counts packets on a packet port. `Packet` is not a [`StreamElem`], so [`Chain`](crate::Chain)
/// and [`Fork`](crate::Fork) do not accept packet ports (a compile error); the pipeline
/// connects packet blocks.
///
/// ```
/// use sdrk_blocks::{Packet, Packets, Ports};
/// assert_eq!(<Packets as Ports>::COUNT, 1);
/// let queue = [Packet::default(); 3];
/// let view: <Packets as Ports>::Ref<'_> = &queue;
/// assert_eq!(<Packets as Ports>::ref_len(&<Packets as Ports>::ref_skip(view, 1)), 2);
/// ```
pub struct Packets;

impl Ports for Packets {
    type Ref<'a> = &'a [Packet];
    type Mut<'a> = &'a mut [Packet];
    const COUNT: usize = 1;

    fn ref_len(view: &Self::Ref<'_>) -> usize {
        view.len()
    }
    fn mut_len(view: &Self::Mut<'_>) -> usize {
        view.len()
    }
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_> {
        skip_ref(view, n)
    }
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_> {
        skip_mut(view, n)
    }
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a> {
        &mut **view
    }
}

/// M streams of `T` side by side (a lane stream): time step after time step, each step M
/// values (lane 0 … M−1). The output of a channelizer: one port carries all its channels.
///
/// The width M is a run-time value (it comes from the configuration of the producing block),
/// not a type parameter; the views carry it. `Progress` of a block with a lane port counts
/// time steps on that port, and [`Ports::ref_len`], [`Ports::mut_len`], [`Ports::ref_skip`]
/// and [`Ports::mut_skip`] count and skip whole steps.
///
/// Every step carries a tag, a `u32`: bit 31 ([`LANE_TAG_FRAME_START`]) marks the first step of
/// a frame, the bits 0 to 15 ([`LANE_TAG_INDEX_MASK`]) are the index of the step within its
/// frame, the others are 0. A producer that knows no frame writes 0; a block with a lane input
/// and a lane output passes the tag of its input step unchanged unless its description says
/// otherwise.
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{Lanes, LanesRef, Ports};
/// assert_eq!(<Lanes<C32> as Ports>::COUNT, 1);
/// let data = [C32::new(1.0, 0.0); 12];
/// let view = LanesRef::new(&data, &[0, 1, 2], 4)?;
/// assert_eq!(<Lanes<C32> as Ports>::ref_len(&view), 3);
/// let rest = <Lanes<C32> as Ports>::ref_skip(view, 2);
/// assert_eq!((rest.steps(), rest.data().len(), rest.tags()), (1, 4, &[2][..]));
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
///
/// A lane stream is not a stream element: a block or a chain that needs a stream rejects it.
///
/// ```compile_fail,E0277
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{Lanes, StreamElem};
/// fn needs_stream<T: StreamElem>() {}
/// needs_stream::<Lanes<C32>>();
/// ```
///
/// ```compile_fail,E0277
/// use sdrk_kernels::C32;
/// use sdrk_blocks::{ChainItem, Lanes};
/// fn passable<T: ChainItem>() {}
/// passable::<Lanes<C32>>();
/// ```
pub struct Lanes<T: StreamElem>(core::marker::PhantomData<T>);

/// The bit of a lane step tag that marks the first step of a frame.
///
/// ```
/// use sdrk_blocks::{LANE_TAG_FRAME_START, LANE_TAG_INDEX_MASK};
/// let tag = LANE_TAG_FRAME_START | 5;
/// assert_eq!((tag >> 31, tag & LANE_TAG_INDEX_MASK), (1, 5));
/// ```
pub const LANE_TAG_FRAME_START: u32 = sdrk_core::kernels::differential_encode::FRAME_START;

/// The bits of a lane step tag that hold the index of the step within its frame.
pub const LANE_TAG_INDEX_MASK: u32 = 0xFFFF;

/// Checks the shape of a lane view: `width >= 1`, `len` a multiple of `width` and one tag per
/// step.
fn lane_shape(len: usize, tags: usize, width: usize) -> Result<()> {
    if width == 0 {
        return Err(crate::Error::InvalidParameter {
            name: "width",
            reason: "a lane stream has at least one lane",
        });
    }
    if !len.is_multiple_of(width) {
        return Err(crate::Error::Core(sdrk_core::Error::LengthMismatch {
            expected: len.div_ceil(width).saturating_mul(width),
            got: len,
        }));
    }
    if tags != len / width {
        return Err(crate::Error::Core(sdrk_core::Error::LengthMismatch {
            expected: len / width,
            got: tags,
        }));
    }
    Ok(())
}

/// The values `i·width .. (i+1)·width`, if they exist.
fn lane_range(i: usize, width: usize) -> Option<core::ops::Range<usize>> {
    let start = i.checked_mul(width)?;
    Some(start..start.checked_add(width)?)
}

/// The read-only view of a [`Lanes`] port: whole time steps of `width` values each, step-major,
/// with one tag per step.
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::LanesRef;
/// let data: Vec<C32> = (0..8).map(|i| C32::new(i as f32, 0.0)).collect();
/// let view = LanesRef::new(&data, &[7, 8], 4)?;
/// assert_eq!((view.width(), view.steps()), (4, 2));
/// assert_eq!(view.step(1).unwrap()[0], C32::new(4.0, 0.0));
/// assert_eq!(view.tags(), [7, 8]);
/// assert!(view.step(2).is_none());
/// // A length that is not a multiple of the width, width 0 or a missing tag is rejected.
/// assert!(LanesRef::new(&data[..7], &[0, 0], 4).is_err());
/// assert!(LanesRef::new(&data, &[], 0).is_err());
/// assert!(LanesRef::new(&data, &[0], 4).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LanesRef<'a, T> {
    data: &'a [T],
    tags: &'a [u32],
    width: usize,
}

impl<'a, T> LanesRef<'a, T> {
    /// A view of `data` as steps of `width` lanes, step `i` with the tag `tags[i]`.
    ///
    /// # Errors
    /// `InvalidParameter` (`width`) for width 0, `LengthMismatch` if `data.len()` is not a
    /// multiple of `width` or `tags.len()` is not the number of steps.
    pub fn new(data: &'a [T], tags: &'a [u32], width: usize) -> Result<Self> {
        lane_shape(data.len(), tags.len(), width)?;
        Ok(Self { data, tags, width })
    }

    /// Number of lanes (values per step).
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of whole time steps (`data().len() / width()`).
    pub fn steps(&self) -> usize {
        self.data.len() / self.width.max(1)
    }

    /// All values, step-major: step 0 lane 0 … M−1, then step 1, …
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    /// The tags, one per step (see [`Lanes`]).
    pub fn tags(&self) -> &'a [u32] {
        self.tags
    }

    /// The `width` values of step `i` (lane 0 first); `None` past the last step.
    pub fn step(&self, i: usize) -> Option<&'a [T]> {
        self.data.get(lane_range(i, self.width)?)
    }
}

/// The writable view of a [`Lanes`] port: room for whole time steps of `width` values each and
/// for one tag per step.
///
/// ```
/// use sdrk_kernels::C32;
/// use sdrk_blocks::LanesMut;
/// let mut data = [C32::default(); 8];
/// let mut tags = [0; 2];
/// let mut view = LanesMut::new(&mut data, &mut tags, 4)?;
/// assert_eq!(view.steps(), 2);
/// view.tags_mut()[1] = 1;
/// view.step_mut(1).unwrap()[3] = C32::new(1.0, 0.0);
/// view.data_mut()[0] = C32::new(2.0, 0.0);
/// assert_eq!(view.step(1).unwrap()[3], C32::new(1.0, 0.0));
/// assert_eq!(data[0], C32::new(2.0, 0.0));
/// assert_eq!(data[7], C32::new(1.0, 0.0));
/// assert_eq!(tags, [0, 1]);
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug)]
pub struct LanesMut<'a, T> {
    data: &'a mut [T],
    tags: &'a mut [u32],
    width: usize,
}

impl<'a, T> LanesMut<'a, T> {
    /// A writable view of `data` as steps of `width` lanes, the tag of step `i` in `tags[i]`.
    ///
    /// # Errors
    /// `InvalidParameter` (`width`) for width 0, `LengthMismatch` if `data.len()` is not a
    /// multiple of `width` or `tags.len()` is not the number of steps.
    pub fn new(data: &'a mut [T], tags: &'a mut [u32], width: usize) -> Result<Self> {
        lane_shape(data.len(), tags.len(), width)?;
        Ok(Self { data, tags, width })
    }

    /// Number of lanes (values per step).
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of whole time steps that fit.
    pub fn steps(&self) -> usize {
        self.data.len() / self.width.max(1)
    }

    /// All values, step-major.
    pub fn data(&self) -> &[T] {
        self.data
    }

    /// All values, step-major, writable.
    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
    }

    /// The tags, one per step (see [`Lanes`]).
    pub fn tags(&self) -> &[u32] {
        self.tags
    }

    /// The tags, writable.
    pub fn tags_mut(&mut self) -> &mut [u32] {
        self.tags
    }

    /// Step `i` for writing: its values and its tag; `None` past the last step.
    pub fn step_and_tag_mut(&mut self, i: usize) -> Option<(&mut [T], &mut u32)> {
        Some((
            self.data.get_mut(lane_range(i, self.width)?)?,
            self.tags.get_mut(i)?,
        ))
    }

    /// The `width` values of step `i`; `None` past the last step.
    pub fn step(&self, i: usize) -> Option<&[T]> {
        self.data.get(lane_range(i, self.width)?)
    }

    /// The `width` values of step `i`, writable; `None` past the last step.
    pub fn step_mut(&mut self, i: usize) -> Option<&mut [T]> {
        self.data.get_mut(lane_range(i, self.width)?)
    }
}

impl<T: StreamElem> Ports for Lanes<T> {
    type Ref<'a> = LanesRef<'a, T>;
    type Mut<'a> = LanesMut<'a, T>;
    const COUNT: usize = 1;

    fn ref_len(view: &Self::Ref<'_>) -> usize {
        view.steps()
    }
    fn mut_len(view: &Self::Mut<'_>) -> usize {
        view.steps()
    }
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_> {
        LanesRef {
            data: skip_ref(view.data, n.saturating_mul(view.width)),
            tags: skip_ref(view.tags, n),
            width: view.width,
        }
    }
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_> {
        LanesMut {
            data: skip_mut(view.data, n.saturating_mul(view.width)),
            tags: skip_mut(view.tags, n),
            width: view.width,
        }
    }
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a> {
        LanesMut {
            data: &mut *view.data,
            tags: &mut *view.tags,
            width: view.width,
        }
    }
}

/// A stream `A` (port a) with packets (port b): the input of an encoder that is driven
/// by a sample clock, or the output of a block that describes its samples by packets. Implemented for `Clocked<A, Packets>`.
///
/// Lockstep applies to port a only: `process` gets `n` clock samples and the queued packets
/// (any number, also none). `Progress::consumed` counts clock samples;
/// [`Block::consumed_packets`](crate::Block::consumed_packets) reports how many packets
/// (from the front of the queue) the same call consumed. The caller resubmits the
/// unconsumed clock samples and packets. The values of the clock samples may be ignored.
/// Port b carries no clock domain and no group delay.
///
/// As an output, `Clocked<A, Packets>` is a stream with packets beside it (`subcarrier_demap`
/// with its tag packets): `Progress::produced` counts samples,
/// [`Block::produced_packets`](crate::Block::produced_packets) the packets of the same call, each
/// with an `index` in the samples of `A`. Either side may be full: the block stops where the next
/// sample or packet has no room.
///
/// [`Ports::ref_len`] and [`Ports::ref_skip`] work on the clock samples; the packets stay
/// untouched (they advance by `consumed_packets`).
///
/// ```
/// use sdrk_blocks::{Clocked, Packet, Packets, Ports};
/// assert_eq!(<Clocked<f32, Packets> as Ports>::COUNT, 2);
/// let clock = [0.0f32; 4];
/// let queue = [Packet::default(); 1];
/// let view: <Clocked<f32, Packets> as Ports>::Ref<'_> = (&clock, &queue);
/// assert_eq!(<Clocked<f32, Packets> as Ports>::ref_len(&view), 4);
/// let rest = <Clocked<f32, Packets> as Ports>::ref_skip(view, 3);
/// assert_eq!((rest.0.len(), rest.1.len()), (1, 1));
/// ```
pub struct Clocked<A: StreamElem, B>(core::marker::PhantomData<(A, B)>);

impl<A: StreamElem> Ports for Clocked<A, Packets> {
    type Ref<'a> = (&'a [A], &'a [Packet]);
    type Mut<'a> = (&'a mut [A], &'a mut [Packet]);
    const COUNT: usize = 2;

    fn ref_len(view: &Self::Ref<'_>) -> usize {
        view.0.len()
    }
    fn mut_len(view: &Self::Mut<'_>) -> usize {
        view.0.len()
    }
    fn ref_skip(view: Self::Ref<'_>, n: usize) -> Self::Ref<'_> {
        (skip_ref(view.0, n), view.1)
    }
    fn mut_skip(view: Self::Mut<'_>, n: usize) -> Self::Mut<'_> {
        (skip_mut(view.0, n), view.1)
    }
    fn mut_reborrow<'a>(view: &'a mut Self::Mut<'_>) -> Self::Mut<'a> {
        (&mut *view.0, &mut *view.1)
    }
}
