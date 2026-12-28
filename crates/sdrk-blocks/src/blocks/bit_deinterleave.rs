//! `bit_deinterleave`: the inverse of `bit_interleave`, block or delay-line deinterleaving of a
//! soft-bit stream (B-bit_deinterleave-1 to B-bit_deinterleave-3).

use sdrk_kernels::{Progress, Rate};

use super::bit_interleave::{BitInterleaveConfig, INTERLEAVE_PARAMS, Interleaver};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{BlockDescription, PortDesc, PortType};
use crate::error::Result;
use crate::storage::Storage;

/// Description of the `bit_deinterleave` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "bit_deinterleave",
    summary: "Undoes bit_interleave: block or delay-line deinterleaving of a soft-bit stream (DAB, DVB-T).",
    details: "The inverse of bit_interleave with the same parameters. Rule delay_lines: element b \
        of a row of branches elements of group values goes through a line of max D - D[b] unit \
        rows, so that after bit_interleave every value is delayed by max D unit rows (counted \
        from the start or the last reset; the input must start at the start of a row). The \
        lines start empty: the first max D unit rows of output are erasures 0.0 and the reading \
        filled is 0, then 1. A change of unit (another DAB sub-channel) or a reset (a service \
        change) empties the lines and restarts the fill. Rules multiplicative and row_column: \
        every block of k or rows times cols values comes out in the original order one block \
        later. store i8 keeps the lines quantised to 8 bits with the full scale scale: the \
        largest DAB sub-channel (55 296 bits per logical frame, unit 3456) needs 414 720 bytes. \
        One value out per value in.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "Interleaved soft bits; above 0 is a 1.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32],
        description: "The soft bits in their original order, delayed; 0.0 until the lines are \
            full.",
    }],
    params: INTERLEAVE_PARAMS,
    required: &[],
};

/// The deinterleaver of a soft-bit stream ([`BitInterleaveConfig`]): `f32` in, `f32` out, one
/// per value; the inverse of [`BitInterleaveBlock`](crate::BitInterleaveBlock).
///
/// Rule `delay_lines` runs `sdrk_proto::fec::DelayLineInterleaver` with the delays
/// `max D − D[b]` (`DelayLines::inverse`), so that the pair delays every value by
/// `max D · unit` rows. Reading 0: `filled`, 1 once the lines are full. Timing: ratio 1, delay
/// `max D · unit · branches · group` values (one block for the block rules). Storage as the
/// interleaver.
///
/// ```
/// use sdrk_kernels::Rate;
/// use sdrk_blocks::{
///     ArenaStorage, BitDeinterleaveBlock, BitInterleaveBlock, BitInterleaveConfig, Block,
/// };
/// let cfg = BitInterleaveConfig::default(); // DAB: 16 branches, bit_reverse, store i8
/// let mut mem = vec![0u8; 1024];
/// let mut st = ArenaStorage::new(&mut mem);
/// let mut il = BitInterleaveBlock::new(&cfg, Rate::hz(1000)?, &mut st)?;
/// let mut de = BitDeinterleaveBlock::new(&cfg, Rate::hz(1000)?, &mut st)?;
/// let x: Vec<f32> = (0..320).map(|i| if i % 3 == 0 { 1.0 } else { -1.0 }).collect();
/// let (mut y, mut z) = (vec![0.0f32; 320], vec![0.0f32; 320]);
/// il.process(&x, &mut y)?;
/// de.process(&y, &mut z)?;
/// assert_eq!(&z[15 * 16..], &x[..320 - 15 * 16]); // max D = 15 rows of 16
/// assert!(z[..15 * 16].iter().all(|&v| v == 0.0));
/// assert_eq!(de.reading(0), Some(("filled", 1.0)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct BitDeinterleaveBlock<S: Storage> {
    inner: Interleaver<S>,
}

impl<S: Storage> core::fmt::Debug for BitDeinterleaveBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BitDeinterleaveBlock")
            .field("inner", &self.inner)
            .finish()
    }
}

impl<S: Storage> BitDeinterleaveBlock<S> {
    /// Creates the block; the lines or blocks come from `storage`.
    ///
    /// # Errors
    /// `InvalidParameter` for an invalid combination, `Storage` when the storage is too small.
    pub fn new(config: &BitInterleaveConfig, _rate_in: Rate, storage: &mut S) -> Result<Self> {
        Ok(Self {
            inner: Interleaver::new(config, true, storage)?,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    ///
    /// # Errors
    /// The errors of the configuration.
    pub fn storage_bytes(config: &BitInterleaveConfig, _rate_in: Rate) -> Result<usize> {
        Interleaver::<S>::storage_bytes(config)
    }

    /// Output rate: the input rate.
    ///
    /// # Errors
    /// None today.
    pub fn rate_out(_config: &BitInterleaveConfig, rate_in: Rate) -> Result<Rate> {
        Ok(rate_in)
    }

    /// The configuration of the block.
    pub fn config(&self) -> BitInterleaveConfig {
        self.inner.config()
    }

    /// Whether the lines (the first block) are full.
    pub fn filled(&self) -> bool {
        self.inner.filled()
    }
}

impl<S: Storage> Block for BitDeinterleaveBlock<S> {
    type In = f32;
    type Out = f32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Progress> {
        self.inner.process(input, output)
    }

    fn timing(&self) -> BlockTiming {
        self.inner.timing()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        self.inner.set_param(&DESCRIPTION, name, value)
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        self.inner.check_param(&DESCRIPTION, name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.inner.config().get(name)
    }

    fn min_input(&self) -> usize {
        1
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        (index == 0).then(|| ("filled", f64::from(u8::from(self.inner.filled()))))
    }
}
