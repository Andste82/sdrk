#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

mod analysis;
mod build;
#[cfg(test)]
mod clocked_test;
pub mod drift;
mod error;
mod groups;
mod kinds;
#[cfg(test)]
mod lane_packets_test;
#[cfg(test)]
mod lanes_test;
mod latency;
mod model;
mod node;
#[cfg(test)]
mod packets_in_test;
mod params;
mod pull;
mod registry;
mod runner;
mod runner_time;
mod schema;
mod storage;
mod structure;
mod structured;
mod time;
mod validate;
pub mod wire;
#[cfg(feature = "yaml")]
mod yaml;

pub use error::{Error, Result};
pub use groups::split_by_groups;
pub use model::{
    AlignMode, AlignSpec, BackendSpec, ContainerSpec, CustomFormat, DEFAULT_EVENT_QUEUE,
    DEFAULT_MAX_CHUNK, DEFAULT_PACKET_QUEUE, DEFAULT_PENDING_PARAMS, DEFAULT_QUEUE, DropPolicy,
    EdgeSpec, EndianSpec, FORMAT_NAMES, FORMAT_VERSION, FormatName, FormatSpec, FullScaleSpec,
    GroupSpec, InputSpec, InputType, LayoutSpec, MAIN_GROUP, MAX_CHUNK_LIMIT,
    MAX_DESCRIPTION_CHARS, MAX_EVENT_QUEUE, MAX_PENDING_PARAMS, NAME_PATTERN, NodeSpec, OutputSpec,
    OutputType, PipelineSpec, PortName, Precision, RateHz, Settings, UnderrunPolicy, is_valid_name,
};
pub use node::{
    ClockedNode, FrameInNode, FrameNode, LanesNode, Node, NodeElem, NodeInput, NodeOutput,
    NodePort, NodeSlice, PacketInNode, PacketOutNode, PairNode, StreamNode, StreamPacketsNode,
};
pub use pull::{PullError, PullSource};
pub use registry::{BlockFactory, BuildOptions, Checked, Limits, PortInfo, PortKind, Registry};
pub use runner::{InputData, NodeStats, Pipeline};
pub use schema::{SCHEMA_FILE, SCHEMA_ID};
pub use sdrk_blocks::{Packet, PacketFlags, StreamElem};
pub use storage::VecStorage;
pub use time::{Event, EventKind, Latency, NodeId, OutputId, ParamTime};
pub use validate::{DiagCode, Diagnostic, GroupEdge, NodeReport, OutputReport, Report};
