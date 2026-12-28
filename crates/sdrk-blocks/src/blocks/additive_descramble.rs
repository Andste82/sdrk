//! `additive_descramble`: the additive (LFSR) descrambler of byte packets or of a soft-bit
//! stream, the receive side of `additive_scramble` (B-additive_scramble-1,
//! B-additive_scramble-2).

use core::marker::PhantomData;

use sdrk_kernels::{Progress, Rate};

use super::additive_scramble::{
    ADDITIVE_PARAMS, Additive, AdditiveScrambleConfig, additive_block, packet_timing,
    process_packets, process_soft,
};
use super::{unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{BlockDescription, PortDesc, PortType};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// Description of the `additive_descramble` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "additive_descramble",
    summary: "Undoes additive_scramble on byte packets or soft bits (DAB, DVB-T energy dispersal).",
    details: "The same operation as additive_scramble with the same parameters, which is its own \
        inverse: on byte packets (the decoded bytes of viterbi) every byte XOR 8 sequence bits, \
        the first the most significant; on soft bits the sign of every value whose sequence bit \
        is 1 flips (0 - v; an erasure stays 0.0, the magnitude stays). The register restarts \
        at every block: restart block with block_bytes 0 at every payload (its fragments, \
        CONTINUED, are one block: a DAB logical frame or FIC block), with block_bytes over that \
        many bytes counted across the packets (1504 for 8 packets of DVB-T, with skip_bytes 1 \
        and skip_period 188 for the sync bytes), with block_bits on a stream. Packets keep \
        their index and flags; the rate does not change.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Packets, PortType::F32],
        description: "Scrambled byte packets, or soft bits (above 0 is a 1).",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets, PortType::F32],
        description: "The descrambled packets or soft bits, the type of the input.",
    }],
    params: ADDITIVE_PARAMS,
    required: &[],
};

additive_block!(
    AdditiveDescrambleBlock,
    DESCRIPTION,
    crate::Packets,
    "The additive descrambler of byte packets ([`AdditiveScrambleConfig`]), the inverse of \
     [`AdditiveScrambleBlock`](crate::AdditiveScrambleBlock) with the same configuration.\n\n\
     ```\n\
     use sdrk_kernels::Rate;\n\
     use sdrk_blocks::{AdditiveDescrambleBlock, AdditiveScrambleConfig, ArenaStorage, Block, Packet};\n\
     use sdrk_proto::PacketFlags;\n\
     let mut arena = ArenaStorage::new(&mut []);\n\
     let cfg = AdditiveScrambleConfig::default();\n\
     let mut d = AdditiveDescrambleBlock::new(&cfg, Rate::hz(1)?, &mut arena)?;\n\
     let p = Packet::new(5, PacketFlags::CRC_OK, &[0x07, 0xBE])?;\n\
     let mut out = [Packet::default(); 1];\n\
     d.process(&[p], &mut out)?;\n\
     assert_eq!((out[0].flags, out[0].data()), (PacketFlags::CRC_OK, &[0, 0][..]));\n\
     # Ok::<(), Box<dyn std::error::Error>>(())\n\
     ```",
    process_packets,
    packet_timing()
);

additive_block!(
    AdditiveDescrambleRealBlock,
    DESCRIPTION,
    f32,
    "The additive descrambler of a soft-bit stream ([`AdditiveScrambleConfig`]): the sign of \
     every value whose sequence bit is 1 flips (`0 - v`, an erasure stays `+0.0`).\n\n\
     ```\n\
     use sdrk_kernels::Rate;\n\
     use sdrk_blocks::{AdditiveDescrambleRealBlock, AdditiveScrambleConfig, ArenaStorage, Block};\n\
     let mut arena = ArenaStorage::new(&mut []);\n\
     let cfg = AdditiveScrambleConfig::default();\n\
     let mut d = AdditiveDescrambleRealBlock::new(&cfg, Rate::hz(1000)?, &mut arena)?;\n\
     let mut out = [9.0f32; 6];\n\
     d.process(&[0.5, -2.0, 0.0, 1.0, 1.0, 0.25], &mut out)?;\n\
     assert_eq!(out, [0.5, -2.0, 0.0, 1.0, 1.0, -0.25]);\n\
     # Ok::<(), Box<dyn std::error::Error>>(())\n\
     ```",
    process_soft,
    unit_timing()
);
