//! The OFDM blocks configured for DAB transmission mode I at 2.048 MS/s, from the numbers of
//! `sdrk_proto::dab` (the configurations that the tests of the blocks share), and
//! [`FrameSource`], the transmitter of random frames for the tests of the synchronisation (feature
//! `std`).

use std::string::String;
use std::vec;
use std::vec::Vec;

use sdrk_blocks::{Block, OfdmModBlock};
use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode as _};
use sdrk_kernels::{C32, Rate, Sdrk};
use sdrk_proto::crc::crc_bits;
use sdrk_proto::dab::{
    self, CIF_COUNT_HIGH, CIF_COUNT_LOW, CIFS_PER_FRAME, FIB, FIB_BYTES, FIB_CRC, FIB_DATA_BYTES,
    FIBS_PER_FIC_BLOCK, MODE_I, SAMPLE_RATE_HZ,
};
use sdrk_testkit::Pcg32;

use crate::VecStorage;
use crate::dab_fig::Node;

#[path = "../../../crates/sdrk-blocks/tests/common/dab.rs"]
mod configs;

pub use configs::*;

/// The symbols of a frame that carry bits: all but the phase reference symbol (EN 300 401 clause
/// 14.2).
pub const DATA_SYMBOLS: usize = MODE_I.symbols_per_frame - 1;
/// The bits of a frame: two per carrier and data symbol (clause 14.5).
pub const FRAME_BITS: usize = DATA_SYMBOLS * 2 * MODE_I.carriers;
/// The PCG32 stream of the bits of [`FrameSource`].
const BITS_STREAM: u64 = 0x0064_6162;

/// The sample rate of mode I, `1 / T` (clause 14.2).
///
/// # Panics
/// Never: the rate is positive.
///
/// ```
/// assert_eq!(sdrk_suite::dab::rate().as_f64(), 2_048_000.0);
/// ```
#[allow(clippy::expect_used, reason = "the rate of mode I is positive")]
pub fn rate() -> Rate {
    Rate::hz(u64::from(SAMPLE_RATE_HZ)).expect("a positive rate")
}

/// One frame of [`FrameSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct SourceFrame {
    /// The number of the frame, from 0.
    pub counter: u32,
    /// The bits of the frame, [`FRAME_BITS`] of them, in the order of the input of `ofdm_mod`.
    pub bits: Vec<bool>,
    /// The samples of the frame, the null symbol first.
    pub samples: Vec<C32>,
}

/// Random bits through `ofdm_mod` ([`ofdm_mod`]) in DAB transmission mode I, frame by frame, with
/// a frame counter. The bits come from a [`Pcg32`] with the seed, the top bit of one `next_u32`
/// per bit.
///
/// ```
/// use sdrk_proto::dab::MODE_I;
/// use sdrk_suite::dab::{FRAME_BITS, FrameSource};
/// let mut source = FrameSource::new(942);
/// let frame = source.next_frame();
/// assert_eq!(frame.counter, 0);
/// assert_eq!((frame.bits.len(), frame.samples.len()), (FRAME_BITS, MODE_I.frame_len()));
/// // The null symbol is silence.
/// assert!(frame.samples[..MODE_I.null_len].iter().all(|v| v.norm_sqr() == 0.0));
/// assert_eq!(source.next_frame().counter, 1);
/// ```
#[derive(Debug)]
pub struct FrameSource {
    modulator: OfdmModBlock<VecStorage>,
    rng: Pcg32,
    counter: u32,
}

impl FrameSource {
    /// A source whose bits come from the seed.
    ///
    /// # Panics
    /// Never: the configuration of mode I is valid.
    #[allow(clippy::expect_used, reason = "the configuration of mode I is valid")]
    pub fn new(seed: u64) -> Self {
        Self {
            modulator: OfdmModBlock::new(&ofdm_mod(), rate(), &mut VecStorage)
                .expect("the transmitter of mode I"),
            rng: Pcg32::new(seed, BITS_STREAM),
            counter: 0,
        }
    }

    /// The next frame.
    ///
    /// # Panics
    /// Never: the transmitter turns the bits of a frame into its samples.
    pub fn next_frame(&mut self) -> SourceFrame {
        self.frame_with(&[])
    }

    /// The next frame, whose first bits are `head`, for example the fast information channel; the
    /// bits behind it are random.
    ///
    /// # Panics
    /// When `head` is longer than a frame.
    #[allow(clippy::expect_used, reason = "the bits of a frame make one frame")]
    pub fn frame_with(&mut self, head: &[bool]) -> SourceFrame {
        let mut bits: Vec<bool> = (0..FRAME_BITS)
            .map(|_| self.rng.next_u32() >> 31 == 1)
            .collect();
        bits[..head.len()].copy_from_slice(head);
        let soft: Vec<f32> = bits.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
        let mut samples = vec![C32::default(); MODE_I.frame_len()];
        let mut done = 0;
        let mut used = 0;
        while done < samples.len() {
            let p = self
                .modulator
                .process(&soft[used..], &mut samples[done..])
                .expect("the transmitter of mode I");
            assert!(p.produced > 0, "the transmitter writes the frame");
            used += p.consumed;
            done += p.produced;
        }
        let counter = self.counter;
        self.counter = self.counter.wrapping_add(1);
        SourceFrame {
            counter,
            bits,
            samples,
        }
    }
}

/// An audio component of an [`EnsembleService`] and its sub-channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsembleAudio {
    /// The sub-channel.
    pub subchid: u32,
    /// Its first capacity unit.
    pub start_cu: u32,
    /// Its protection: the UEP table index, or the option and the level of EEP with the size in
    /// capacity units.
    pub protection: EnsembleProtection,
    /// The audio type `ASCTy`: 0 for MP2, 63 for DAB+.
    pub ascty: u32,
}

/// The protection in FIG 0/1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsembleProtection {
    /// The short form: the index of the UEP table.
    Uep(u32),
    /// The long form.
    Eep {
        /// 0 for the profiles A, 1 for B.
        option: u32,
        /// The level less 1.
        level: u32,
        /// The capacity units.
        size: u32,
    },
}

/// A programme service of an [`Ensemble`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsembleService {
    /// The identifier, 16 bits.
    pub sid: u32,
    /// The label, at most 16 characters of the EBU Latin set.
    pub label: String,
    /// The programme type.
    pub pty: u32,
    /// The components, the primary one first.
    pub components: Vec<EnsembleAudio>,
}

/// What an [`EnsembleSource`] sends in its fast information channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ensemble {
    /// The identifier.
    pub eid: u32,
    /// The label, at most 16 characters of the EBU Latin set.
    pub label: String,
    /// The services.
    pub services: Vec<EnsembleService>,
}

/// A change of the multiplex configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reconfiguration {
    /// The CIF count of its first CIF.
    pub at: u32,
    /// The services from then on.
    pub services: Vec<EnsembleService>,
}

/// A frame of an [`EnsembleSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct EnsembleFrame {
    /// The CIF count of its first CIF.
    pub cif: u32,
    /// The 12 blocks of the fast information channel, [`FIB_BYTES`] each.
    pub fibs: Vec<u8>,
    /// The frame.
    pub frame: SourceFrame,
}

/// The transmitter of an [`Ensemble`]: its groups (FIG 0/0, 0/1, 0/2, 0/17 and 1) in blocks with
/// their CRC, through the energy dispersal, the mother code and the puncturing of the fast
/// information channel into the first bits of the frames of a [`FrameSource`]; the other bits
/// are random.
///
/// ```
/// use sdrk_suite::dab::{Ensemble, EnsembleSource};
/// let e = Ensemble { eid: 0x10BC, label: "Test".into(), services: vec![] };
/// let mut source = EnsembleSource::new(964, e, None, 4996);
/// let first = source.next_frame();
/// assert_eq!((first.cif, first.fibs.len()), (4996, 12 * 32));
/// assert_eq!(source.next_frame().cif, 0);
/// ```
#[derive(Debug)]
pub struct EnsembleSource {
    frames: FrameSource,
    ensemble: Ensemble,
    change: Option<Reconfiguration>,
    cif: u32,
    /// The labels and programme types wait for their turn.
    turn: usize,
}

/// The CIFs before a reconfiguration in which it is announced: six seconds (EN 300 401 clause
/// 6.4.2), less than one turn of the lower counter.
const ANNOUNCED: u32 = 240;
const COUNTS: u32 = CIF_COUNT_HIGH * CIF_COUNT_LOW;

impl EnsembleSource {
    /// A source with the bits of the seed behind the channel, whose first CIF has the count `cif`.
    pub fn new(seed: u64, ensemble: Ensemble, change: Option<Reconfiguration>, cif: u32) -> Self {
        Self {
            frames: FrameSource::new(seed),
            ensemble,
            change,
            cif,
            turn: 0,
        }
    }

    /// The next frame.
    ///
    /// # Panics
    /// When the groups of the services do not fit into the channel.
    pub fn next_frame(&mut self) -> EnsembleFrame {
        let cif = self.cif;
        let mut fibs = Vec::new();
        for k in 0..CIFS_PER_FRAME as u32 {
            fibs.extend(self.block((cif + k) % COUNTS, k == 0));
        }
        self.cif = (cif + CIFS_PER_FRAME as u32) % COUNTS;
        let bits = encode_fic(&fibs);
        EnsembleFrame {
            cif,
            fibs,
            frame: self.frames.frame_with(&bits),
        }
    }

    /// The CIFs from `cif` to the reconfiguration, if it is not over.
    fn ahead(&self, cif: u32) -> Option<u32> {
        let change = self.change.as_ref()?;
        let ahead = (change.at + COUNTS - cif) % COUNTS;
        (ahead > 0 && ahead < COUNTS / 2).then_some(ahead)
    }

    /// The three blocks of the CIF `cif`.
    fn block(&mut self, cif: u32, first: bool) -> Vec<u8> {
        let ahead = self.ahead(cif);
        if let (None, Some(change)) = (ahead, &self.change)
            && (cif + COUNTS - change.at) % COUNTS < COUNTS / 2
        {
            self.ensemble.services.clone_from(&change.services);
            self.change = None;
        }
        let announced = ahead.is_some_and(|a| a <= ANNOUNCED);
        let mut figs: Vec<Vec<u8>> = Vec::new();
        if first {
            let info = fig(0)
                .uint("ext", 0)
                .uint("eid", self.ensemble.eid)
                .uint("change", if announced { 3 } else { 0 })
                .uint("cif_high", cif / CIF_COUNT_LOW)
                .uint("cif_low", cif % CIF_COUNT_LOW)
                .uint(
                    "occurrence",
                    self.change.as_ref().map_or(0, |c| c.at) % CIF_COUNT_LOW,
                );
            figs.push(encode_fig(info));
        }
        // The next configuration takes the place of the current one in every other CIF.
        let next = announced && cif % 2 == 1;
        let services = match &self.change {
            Some(change) if next => &change.services,
            _ => &self.ensemble.services,
        };
        figs.extend(organisation(services, next));
        let mut names = vec![label_fig(0, "eid", self.ensemble.eid, &self.ensemble.label)];
        for s in &self.ensemble.services {
            names.push(label_fig(1, "sid", s.sid, &s.label));
            let pty = Node::new().uint("sid", s.sid).uint("pty", s.pty);
            names.push(encode_fig(fig(0).uint("ext", 17).item(pty)));
        }
        let mut blocks: Vec<Vec<u8>> = vec![Vec::new(); FIBS_PER_FIC_BLOCK];
        for f in figs {
            let room = blocks
                .iter_mut()
                .find(|b| b.len() + f.len() <= FIB_DATA_BYTES);
            room.expect("the configuration fits into a CIF").extend(f);
        }
        // The names fill what is left, in turn.
        for b in &mut blocks {
            for _ in 0..names.len() {
                let f = &names[self.turn % names.len()];
                if b.len() + f.len() > FIB_DATA_BYTES {
                    break;
                }
                b.extend(f);
                self.turn += 1;
            }
        }
        blocks.iter().flat_map(|b| close_fib(b)).collect()
    }
}

fn fig(kind: u32) -> Node {
    Node::new().uint("type", kind)
}

/// The bytes of one group by the table [`FIB`].
fn encode_fig(fig: Node) -> Vec<u8> {
    Node::new().item(fig).encode(&FIB)
}

fn label_fig(ext: u32, id: &str, value: u32, label: &str) -> Vec<u8> {
    let f = fig(1).uint("ext", ext).uint(id, value);
    let text = std::format!("{label:<16}");
    encode_fig(f.text("label", &text).uint("short_mask", 0xFF00))
}

/// FIG 0/1 and 0/2 of the services, one group per service.
fn organisation(services: &[EnsembleService], next: bool) -> Vec<Vec<u8>> {
    let head = |ext| fig(0).uint("cn", next.into()).uint("ext", ext);
    let mut figs = Vec::new();
    for s in services {
        let mut subs = head(1);
        let mut service = Node::new().uint("sid", s.sid);
        for (i, c) in s.components.iter().enumerate() {
            let sub = Node::new()
                .uint("subchid", c.subchid)
                .uint("start_cu", c.start_cu);
            subs = subs.item(match c.protection {
                EnsembleProtection::Uep(index) => sub.uint("table_index", index),
                EnsembleProtection::Eep {
                    option,
                    level,
                    size,
                } => sub
                    .uint("long", 1)
                    .uint("option", option)
                    .uint("level", level)
                    .uint("size_cu", size),
            });
            let component = Node::new()
                .uint("ascty", c.ascty)
                .uint("subchid", c.subchid)
                .uint("primary", (i == 0).into());
            service = service.item(component);
        }
        figs.push(encode_fig(subs));
        figs.push(encode_fig(head(2).item(service)));
    }
    figs
}

/// A fast information block: the groups, the end marker, the padding and the CRC.
fn close_fib(groups: &[u8]) -> Vec<u8> {
    let mut fib = groups.to_vec();
    if fib.len() < FIB_DATA_BYTES {
        fib.push(0xFF);
    }
    fib.resize(FIB_DATA_BYTES, 0);
    let bits: Vec<u8> = fib.iter().flat_map(|&b| FIB_CRC.byte_bits(b)).collect();
    let crc = crc_bits(&FIB_CRC, &bits);
    fib.extend([(crc >> 8) as u8, crc as u8]);
    fib
}

/// The coded bits of the fast information channel of a frame (EN 300 401 clauses 10 and 11.2) from
/// its blocks: the energy dispersal, the mother code and the puncturing per CIF.
///
/// # Panics
/// When `fibs` is no multiple of the blocks of a CIF.
#[allow(clippy::expect_used, reason = "the codes of the standard are valid")]
pub fn encode_fic(fibs: &[u8]) -> Vec<bool> {
    let (blocks, rest) = fibs.as_chunks::<{ FIBS_PER_FIC_BLOCK * FIB_BYTES }>();
    assert!(rest.is_empty(), "whole blocks");
    let code =
        ConvCode::new(dab::MOTHER_CODE_K, &dab::MOTHER_CODE_GENERATORS, 0).expect("the code");
    let profile = dab::fic().expect("the profile");
    let mut out = Vec::new();
    for block in blocks {
        let mut register = dab::energy_dispersal().expect("the register");
        let mut bits: Vec<u8> = block
            .iter()
            .flat_map(|&b| (0..8).rev().map(move |i| b >> i & 1))
            .map(|b| b ^ register.next_bit())
            .collect();
        bits.extend([0; dab::TAIL_BITS]);
        let mut mother = vec![0u8; bits.len() * dab::OUTPUTS];
        Sdrk.convolutional_encode(&code, &bits, &mut mother)
            .expect("the lengths");
        let mut coded = vec![0u8; profile.coded_len()];
        profile.puncture(&mother, &mut coded).expect("the lengths");
        out.extend(coded.iter().map(|&b| b == 1));
    }
    out
}
