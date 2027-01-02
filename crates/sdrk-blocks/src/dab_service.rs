//! The table of contents of a DAB ensemble (ETSI EN 300 401) from the texts of `dab_fic_decode`
//! or `dab_demod`, and the sub-channel of a selected service.

use sdrk_proto::bit_fields::{Charset, Fields};
use sdrk_proto::dab::{
    self, CIF_BITS, CIF_COUNT_HIGH, CIF_COUNT_LOW, CIFS_PER_FRAME, EepProfile, FIC_FIELD,
    FRAME_BITS, FrameField, UEP,
};
use sdrk_proto::fec::PatternPuncture;
use sdrk_proto::{Packet, PacketFlags};

use crate::block::Block;
use crate::blocks::frame_clock::{Counter, FrameClockBlock, FrameClockConfig};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The sub-channels of an ensemble (clause 6.2.1).
const SUBCHANNELS: usize = 64;
/// The most services that [`DabService`] keeps.
pub const DAB_SERVICES_MAX: usize = 64;
/// The most service components that [`DabService`] keeps.
pub const DAB_COMPONENTS_MAX: usize = 128;
/// The most labels that [`DabService`] keeps, of the ensemble, the services and the components.
pub const DAB_LABELS_MAX: usize = 128;
/// The longest label in UTF-8: 16 characters of up to 3 bytes.
pub const DAB_LABEL_BYTES: usize = 48;

/// The frames without a new entry after which a table counts as complete: the organisation of
/// the multiplex repeats every frame (clause 6.1).
const QUIET_FRAMES: u32 = 4;
/// A service that is missing in so many rounds of the service organisation (FIG 0/2) is gone.
const MISSING_ROUNDS: u32 = 250;
/// The code of a sub-channel whose protection is not known to this table.
const UNKNOWN_PROTECTION: u32 = u32::MAX;
/// The long labels that are put together at the same time.
const LABELS_IN_PARTS: usize = 3;
/// The CIF count runs from 0 to one less.
const COUNTS: u64 = (CIF_COUNT_HIGH * CIF_COUNT_LOW) as u64;
/// The soft bits of the FIC that belong to one CIF.
const FIC_BLOCK: u64 = (FIC_FIELD.length / CIFS_PER_FRAME) as u64;
/// The protection code of the first EEP profile in a [`Sub`]; below it the index of the UEP table.
const EEP: u32 = 64;

static COUNTERS: [Counter<'static>; 2] = [
    Counter {
        name: "cif_high",
        modulo: CIF_COUNT_HIGH,
    },
    Counter {
        name: "cif_low",
        modulo: CIF_COUNT_LOW,
    },
];

/// A sub-channel: start and size in capacity units, the protection code; free with size 0.
type Sub = [u32; 3];
/// A service: 1 if used, its identifier, its number of components, its programme type plus 1, the
/// round in which it was sent last.
type Service = [u32; 5];
/// A component: 1 if used, the service, `tmid`, the sub-channel or the packet component
/// identifier (`tmid` 3), its type, 1 if primary, 1 under access control, 1 if the list of the
/// components in progress has it.
type Component = [u32; 8];
/// The key of a label: the length plus 1, the kind, the identifier, the component in the service,
/// the type of its group (1 or 2).
type LabelKey = [u32; 5];
type LabelText = [[u8; 16]; DAB_LABEL_BYTES / 16];

/// What a label names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Named {
    Ensemble = 1,
    Service = 2,
    Component = 3,
}

/// The coding of an audio service component (TS 101 756, table 2a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DabAudio {
    /// DAB: MPEG-1 and MPEG-2 audio layer II (`ASCTy` 0).
    Mp2,
    /// DAB+: HE-AAC v2 (`ASCTy` 63).
    Aac,
}

/// The error protection of a sub-channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DabProtection {
    /// Unequal error protection: the index of the table `sdrk_proto::dab::UEP`.
    Uep(u8),
    /// Equal error protection.
    Eep(EepProfile),
}

/// The sub-channel of a service and how it is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DabSubchannel {
    /// The identifier of the service.
    pub sid: u32,
    /// The identifier of the sub-channel.
    pub subchid: u8,
    /// Its first capacity unit in a CIF.
    pub start_cu: u32,
    /// Its capacity units.
    pub size_cu: u32,
    /// Its error protection.
    pub protection: DabProtection,
    /// The coding of the audio.
    pub audio: DabAudio,
}

impl DabSubchannel {
    /// The puncturing of a logical frame.
    ///
    /// # Errors
    /// `Proto` if the size does not fit the protection profile.
    ///
    /// ```
    /// use sdrk_blocks::{DabAudio, DabProtection, DabSubchannel};
    /// use sdrk_proto::dab::EepProfile;
    /// let s = DabSubchannel {
    ///     sid: 0xD210, subchid: 5, start_cu: 54, size_cu: 72,
    ///     protection: DabProtection::Eep(EepProfile::A3), audio: DabAudio::Aac,
    /// };
    /// assert_eq!((s.puncture()?.coded_len(), s.kbps(), s.interleaving_unit()?), (4608, 96, 288));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn puncture(&self) -> Result<PatternPuncture> {
        Ok(match self.protection {
            DabProtection::Uep(i) => dab::uep(i.into())?,
            DabProtection::Eep(p) => dab::eep(p, self.size_cu)?,
        })
    }

    /// The bit rate of the decoded bits in kbit/s.
    pub fn kbps(&self) -> u32 {
        match self.protection {
            DabProtection::Uep(i) => UEP.get(usize::from(i)).map_or(0, |e| e.kbps.into()),
            DabProtection::Eep(p) => {
                (self.size_cu / p.units_per_n()).saturating_mul(p.kbps_per_n())
            }
        }
    }

    /// The soft bits of the sub-channel in a CIF.
    ///
    /// # Errors
    /// `Proto` if it leaves the CIF.
    pub fn field(&self) -> Result<FrameField> {
        Ok(dab::subchannel_field(self.start_cu, self.size_cu)?)
    }

    /// The unit of the time interleaving (`unit` of the kind `bit_deinterleave`).
    ///
    /// # Errors
    /// `Proto` for an empty sub-channel.
    pub fn interleaving_unit(&self) -> Result<usize> {
        let bits = self.size_cu as usize * dab::CAPACITY_UNIT_BITS;
        Ok(dab::time_interleaving_unit(bits)?)
    }
}

/// A change of the state of [`DabService`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DabEvent {
    /// A new multiplex configuration holds from the soft bit `index` on, the first one of the CIF
    /// with the count `cif`.
    Reconfigured {
        /// The soft bit in the stream of the frames.
        index: u64,
        /// The CIF count, 0 to 4999.
        cif: u32,
    },
    /// The sub-channel of the selected service is known or has changed; `None`: the table has none
    /// for it, because the service is gone or because the table does not know it yet, as after a
    /// change without an announcement.
    Selected(Option<DabSubchannel>),
    /// An entry or a label of the table is new or has changed.
    Changed,
    /// Every service has its components, sub-channels and label, and no entry was new for 4
    /// frames; once per configuration.
    Complete,
}

/// A service of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DabServiceEntry<'a> {
    /// The identifier, 16 bits for a programme service, 32 bits for a data service.
    pub sid: u32,
    /// The label without the spaces at its end, empty if it is not known yet.
    pub label: &'a str,
    /// The code of the programme type (`sdrk_proto::dab::programme_type`), if it is sent.
    pub programme_type: Option<u32>,
    /// The number of its components.
    pub components: u32,
}

/// The two parts of a long label (FIG type 2) as they come in.
#[derive(Debug, Clone, Copy)]
struct Parts {
    key: LabelKey,
    toggle: u32,
    last: u32,
    ucs2: bool,
    /// Bit `n`: the segment `n` is there.
    seen: u32,
    bytes: [[u8; 32]; 8],
    lens: [usize; 8],
}

impl Parts {
    /// The label of all segments.
    fn label(&self) -> ([u8; DAB_LABEL_BYTES], usize) {
        let (mut raw, mut used) = ([0; 64], 0);
        for (bytes, &len) in self
            .bytes
            .iter()
            .zip(&self.lens)
            .take(self.last as usize + 1)
        {
            for (to, from) in raw.iter_mut().skip(used).zip(bytes.iter().take(len)) {
                *to = *from;
            }
            used = (used + len).min(raw.len());
        }
        let charset = if self.ucs2 {
            Charset::Ucs2
        } else {
            Charset::Utf8
        };
        let (mut text, mut len) = ([0; DAB_LABEL_BYTES], 0);
        charset.chars(raw.get(..used).unwrap_or_default(), &mut |c| {
            push(&mut text, &mut len, c);
        });
        (text, len)
    }
}

/// Keeps the entries of a table that `keep` accepts, in their order; the free ones follow.
fn retain<const N: usize>(slots: &mut [[u32; N]], keep: impl Fn(&[u32; N]) -> bool) {
    let mut kept = 0;
    for i in 0..slots.len() {
        let Some(v) = slots.get(i).copied().filter(|v| v[0] == 1 && keep(v)) else {
            continue;
        };
        if let Some(slot) = slots.get_mut(kept) {
            *slot = v;
        }
        kept += 1;
    }
    slots.iter_mut().skip(kept).for_each(|v| *v = [0; N]);
}

/// The list of the components of a service as it comes in, one text each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Listing {
    next: bool,
    sid: u32,
    index: u64,
    count: u32,
    /// The components that have come.
    come: u32,
}

/// A multiplex configuration.
struct Tables<S: Storage> {
    subs: S::Buf<Sub>,
    services: S::Buf<Service>,
    components: S::Buf<Component>,
    /// The rounds of the service organisation: a new one begins with the first service that comes
    /// again.
    round: u32,
    /// A list of components has changed the table, but its end has not come yet.
    unreported: bool,
}

impl<S: Storage> Tables<S> {
    fn new(storage: &mut S) -> Result<Self> {
        Ok(Self {
            subs: storage.alloc(SUBCHANNELS)?,
            services: storage.alloc(DAB_SERVICES_MAX)?,
            components: storage.alloc(DAB_COMPONENTS_MAX)?,
            round: 0,
            unreported: false,
        })
    }

    fn clear_subs(&mut self) {
        self.subs.as_mut().fill(Sub::default());
    }

    fn clear_services(&mut self) {
        self.services.as_mut().fill(Service::default());
        self.components.as_mut().fill(Component::default());
        self.round = 0;
        self.unreported = false;
    }

    fn clear(&mut self) {
        self.clear_subs();
        self.clear_services();
    }

    fn sub(&self, id: u32) -> Option<&Sub> {
        self.subs.as_ref().get(id as usize).filter(|s| s[1] > 0)
    }

    fn used_services(&self) -> impl Iterator<Item = &Service> {
        self.services.as_ref().iter().take_while(|s| s[0] == 1)
    }

    fn used_components(&self, sid: u32) -> impl Iterator<Item = &Component> {
        let used = self.components.as_ref().iter().take_while(|c| c[0] == 1);
        used.filter(move |c| c[1] == sid)
    }

    /// A list of `components` components of the service `sid` begins; whether the table changes,
    /// `None` without room for the service.
    fn service(&mut self, sid: u32, components: u32) -> Option<bool> {
        let slots = self.services.as_mut();
        let slot = slots.iter_mut().find(|s| s[0] == 0 || s[1] == sid)?;
        let known = slot[0] == 1;
        let again = known && slot[4] == self.round;
        if again {
            self.round = self.round.wrapping_add(1);
        }
        let changed = !known || slot[2] != components;
        *slot = [1, sid, components, slot[3], self.round];
        for c in self.components.as_mut().iter_mut().filter(|c| c[1] == sid) {
            c[7] = 0;
        }
        Some(changed | (again && self.drop_missing()))
    }

    /// Takes out the services that the transmitter does not send any more. The rounds stand still
    /// while nothing is received, so a fade takes out nothing.
    fn drop_missing(&mut self) -> bool {
        let round = self.round;
        let gone = |s: &Service| round.wrapping_sub(s[4]) > MISSING_ROUNDS;
        if !self.used_services().any(gone) {
            return false;
        }
        retain(self.services.as_mut(), |s| !gone(s));
        let services = self.services.as_ref();
        retain(self.components.as_mut(), |c| {
            services.iter().any(|s| s[0] == 1 && s[1] == c[1])
        });
        true
    }

    /// Writes a component; whether it is new or has changed.
    fn component(&mut self, c: Component) -> bool {
        let slots = self.components.as_mut();
        let slot = slots
            .iter_mut()
            .find(|s| s[0] == 0 || s.get(1..4) == c.get(1..4));
        slot.is_some_and(|s| {
            let mut new = c;
            // FIG 0/3 has given the sub-channel of a component in packet mode.
            if s[0] == 1 && c[2] == 3 {
                new[4] = s[4];
            }
            let old = core::mem::replace(s, new);
            old.get(..7) != new.get(..7)
        })
    }

    /// The list of the service `sid` is over: the components that it does not have are gone.
    fn end_list(&mut self, sid: u32) -> bool {
        let gone = |c: &Component| c[1] == sid && c[7] == 0;
        let any = self.used_components(sid).any(gone);
        if any {
            retain(self.components.as_mut(), |c| !gone(c));
        }
        any
    }
}

/// The ensemble table of DAB and the choice of a service: a controller that an application or a
/// block feeds with the packets of `dab_demod` (or `dab_fic_decode`) and asks for events.
///
/// The table holds the current configuration of the multiplex. The next one, which the
/// transmitter announces (the flag `cn` and FIG 0/0, clauses 6.4.1 and 6.5), is collected beside
/// it and takes its place at the announced CIF. The CIF count comes from FIG 0/0 and goes on
/// over frames without it with a [`FrameClockBlock`]. A sub-channel that changes without an
/// announcement, or another ensemble, starts the table anew. Every list of the components of a
/// service replaces the one before it, and a service that is not sent any more leaves the table.
/// A label of FIG type 2 goes before one of type 1 (clause 5.2.2.3.4). Entries that set a bit
/// reserved for future use are ignored (clause 5.2.2), and a component under access control is
/// counted but not given as audio (clause 6.3.1).
///
/// ```
/// use sdrk_blocks::{ArenaStorage, DabEvent, DabService, Packet};
/// use sdrk_proto::PacketFlags;
/// let mut mem = vec![0u8; DabService::<ArenaStorage<'_>>::storage_bytes()? + 16];
/// let mut s = DabService::new(&mut ArenaStorage::new(&mut mem))?;
/// s.select_id(0xD210);
/// for text in [
///     r#"{"type":0,"len":5,"cn":false,"oe":false,"pd":false,"ext":1,"subchid":5,"start_cu":54,"long":true,"option":0,"level":2,"size_cu":72}"#,
///     r#"{"type":0,"len":6,"cn":false,"oe":false,"pd":false,"ext":2,"sid":53776,"caid":0,"components":1,"tmid":0,"ascty":63,"subchid":5,"primary":true,"ca":false}"#,
/// ] {
///     s.update(&Packet::new(0, PacketFlags::CRC_OK, text.as_bytes())?)?;
/// }
/// let mut events = core::iter::from_fn(|| s.next_event());
/// let Some(DabEvent::Selected(Some(sub))) = events.next() else { panic!() };
/// assert_eq!((sub.start_cu, sub.size_cu, sub.kbps()), (54, 72, 96));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DabService<S: Storage> {
    current: Tables<S>,
    next: Tables<S>,
    keys: S::Buf<LabelKey>,
    texts: S::Buf<LabelText>,
    /// The oldest one first.
    parts: [Option<Parts>; LABELS_IN_PARTS],
    listing: Option<Listing>,
    eid: Option<u32>,
    clock: FrameClockBlock<S>,
    /// The first soft bit of the last frame, and whether its CIF count is known.
    start: Option<u64>,
    counted: bool,
    /// The change flags and the CIF count of the announced configuration.
    announced: Option<(u32, u64)>,
    /// The selected service: its identifier or its label.
    want_id: Option<u32>,
    want_label: [u8; DAB_LABEL_BYTES],
    want_len: usize,
    /// The service that the label has led to. Its label may change while it plays.
    bound: Option<u32>,
    selected: Option<DabSubchannel>,
    /// The frames since the last new entry.
    quiet: u32,
    complete: bool,
    events: Events,
}

/// The events that are not fetched yet.
#[derive(Debug, Clone, Copy, Default)]
struct Events {
    reconfigured: Option<(u64, u32)>,
    selected: bool,
    changed: bool,
    complete: bool,
}

impl<S: Storage> core::fmt::Debug for DabService<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DabService")
            .field("eid", &self.eid)
            .field("selected", &self.selected)
            .field("announced", &self.announced)
            .field("complete", &self.complete)
            .finish_non_exhaustive()
    }
}

fn clock_config() -> FrameClockConfig<'static> {
    FrameClockConfig {
        period: FRAME_BITS as f64,
        counters: &COUNTERS,
        step: CIFS_PER_FRAME as u32,
        ..FrameClockConfig::default()
    }
}

/// The label of `f` as UTF-8 without the spaces at its end.
fn label_of(f: &Fields<'_>) -> Option<([u8; DAB_LABEL_BYTES], usize)> {
    let (mut text, mut len) = ([0; DAB_LABEL_BYTES], 0);
    let put = &mut |c| push(&mut text, &mut len, c);
    f.text("label", put).then_some((text, len))
}

/// Appends `c` to a label; what does not fit is left out.
fn push(text: &mut [u8; DAB_LABEL_BYTES], len: &mut usize, c: char) {
    let mut utf8 = [0; 4];
    let bytes = c.encode_utf8(&mut utf8).as_bytes();
    if let Some(slot) = text.get_mut(*len..*len + bytes.len()) {
        slot.copy_from_slice(bytes);
        *len += bytes.len();
    }
}

impl<S: Storage> DabService<S> {
    /// An empty table.
    ///
    /// # Errors
    /// `Storage` if `storage` is too small.
    pub fn new(storage: &mut S) -> Result<Self> {
        Ok(Self {
            current: Tables::new(storage)?,
            next: Tables::new(storage)?,
            keys: storage.alloc(DAB_LABELS_MAX)?,
            texts: storage.alloc(DAB_LABELS_MAX)?,
            parts: [None; LABELS_IN_PARTS],
            listing: None,
            eid: None,
            clock: FrameClockBlock::new(&clock_config(), storage)?,
            start: None,
            counted: false,
            announced: None,
            want_id: None,
            want_label: [0; DAB_LABEL_BYTES],
            want_len: 0,
            bound: None,
            selected: None,
            quiet: 0,
            complete: false,
            events: Events::default(),
        })
    }

    /// Exact bytes of storage for an arena that starts at a 16-byte aligned address.
    ///
    /// # Errors
    /// None in practice.
    pub fn storage_bytes() -> Result<usize> {
        let mut plan = Plan::default();
        for _ in 0..2 {
            plan.add::<Sub>(SUBCHANNELS)?;
            plan.add::<Service>(DAB_SERVICES_MAX)?;
            plan.add::<Component>(DAB_COMPONENTS_MAX)?;
        }
        plan.add::<LabelKey>(DAB_LABELS_MAX)?;
        plan.add::<LabelText>(DAB_LABELS_MAX)?;
        Ok(plan.bytes())
    }

    /// Empties the table; the selection stays.
    pub fn reset(&mut self) {
        self.events = Events::default();
        self.clear();
        self.clock.reset();
        self.start = None;
        self.counted = false;
    }

    fn clear(&mut self) {
        self.current.clear();
        self.next.clear();
        self.keys.as_mut().fill(LabelKey::default());
        self.parts = [None; LABELS_IN_PARTS];
        self.listing = None;
        self.bound = None;
        self.eid = None;
        self.announced = None;
        self.complete = false;
        self.quiet = 0;
        // What an application has not fetched belongs to the table that is gone.
        self.events.complete = false;
        self.events.reconfigured = None;
        self.resolve();
    }

    /// Selects the audio of the service `sid`: its primary component, or the first other one if
    /// the primary one is no audio that can be decoded.
    pub fn select_id(&mut self, sid: u32) {
        self.want_id = Some(sid);
        self.want_len = 0;
        self.bound = None;
        self.resolve();
    }

    /// Selects the audio of the service with the label `label` (spaces at its end do not count), as
    /// [`select_id`](Self::select_id) does; of several services the first one with audio.
    /// The selection stays with this service when its label changes, until the service is gone.
    ///
    /// # Errors
    /// `InvalidParameter` (`label`) for an empty one or more than [`DAB_LABEL_BYTES`] bytes.
    pub fn select_label(&mut self, label: &str) -> Result<()> {
        let label = label.trim_end().as_bytes();
        let slot = self.want_label.get_mut(..label.len());
        let (Some(slot), false) = (slot, label.is_empty()) else {
            return Err(Error::InvalidParameter {
                name: "label",
                reason: "a label of 1 to 48 bytes",
            });
        };
        slot.copy_from_slice(label);
        self.want_len = label.len();
        self.want_id = None;
        self.bound = None;
        self.resolve();
        Ok(())
    }

    /// Ends the selection.
    pub fn deselect(&mut self) {
        self.want_id = None;
        self.want_len = 0;
        self.bound = None;
        self.resolve();
    }

    /// The sub-channel of the selected service, if it is known.
    pub fn selected(&self) -> Option<DabSubchannel> {
        self.selected
    }

    /// The identifier of the ensemble.
    pub fn ensemble_id(&self) -> Option<u32> {
        self.eid
    }

    /// The label of the ensemble, empty if it is not known yet.
    pub fn ensemble_label(&self) -> &str {
        self.eid
            .map_or("", |eid| self.label(Named::Ensemble, eid, 0))
    }

    /// Whether the table is complete ([`DabEvent::Complete`]).
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// The services in the order in which they came.
    pub fn services(&self) -> impl Iterator<Item = DabServiceEntry<'_>> {
        self.current.used_services().map(|s| DabServiceEntry {
            sid: s[1],
            label: self.label(Named::Service, s[1], 0),
            programme_type: s[3].checked_sub(1),
            components: s[2],
        })
    }

    /// The audio sub-channels of the service `sid` that are free of access control, the primary
    /// one first.
    pub fn audio(&self, sid: u32) -> impl Iterator<Item = DabSubchannel> {
        let of = move |primary| {
            let audio = self
                .current
                .used_components(sid)
                .filter(|c| c[2] == 0 && c[6] == 0);
            audio.filter(move |c| c[5] == primary)
        };
        of(1)
            .chain(of(0))
            .filter_map(move |c| self.subchannel(sid, c))
    }

    /// The label of the component `scids` of the service `sid`, empty if there is none.
    pub fn component_label(&self, sid: u32, scids: u32) -> &str {
        self.label(Named::Component, sid, scids)
    }

    /// The CIF count of the first CIF of the last frame, if FIG 0/0 has given it.
    pub fn cif_count(&self) -> Option<u32> {
        self.counted.then_some(self.clock.count() as u32)
    }

    /// The CIF count at which an announced configuration takes effect.
    pub fn announced(&self) -> Option<u32> {
        self.announced.map(|a| a.1 as u32)
    }

    /// The next event since the last call, until there is none.
    pub fn next_event(&mut self) -> Option<DabEvent> {
        if let Some((index, cif)) = self.events.reconfigured.take() {
            return Some(DabEvent::Reconfigured { index, cif });
        }
        if core::mem::take(&mut self.events.selected) {
            return Some(DabEvent::Selected(self.selected));
        }
        if core::mem::take(&mut self.events.changed) {
            return Some(DabEvent::Changed);
        }
        core::mem::take(&mut self.events.complete).then_some(DabEvent::Complete)
    }

    /// Takes a text of `dab_demod` or `dab_fic_decode`, in their order. Texts with faults and
    /// unknown groups are ignored.
    ///
    /// # Errors
    /// None in practice (the texts of the clock have their room).
    pub fn update(&mut self, packet: &Packet) -> Result<()> {
        let Ok(text) = core::str::from_utf8(packet.data()) else {
            return Ok(());
        };
        let f = Fields::new(text);
        if f.get("frame").is_some() {
            self.frame(packet.index)?;
            self.advance(packet.index);
            return Ok(());
        }
        if f.get("error").is_some() {
            return Ok(());
        }
        // `dab_fic_decode` gives no texts for the frames: a later index stands for them.
        let later = self.start.and_then(|s| packet.index.checked_sub(s));
        if let Some(frames @ 1..) = later.map(|n| n / FRAME_BITS as u64) {
            self.frame(self.start.unwrap_or(0) + frames * FRAME_BITS as u64)?;
        }
        let kind = (f.uint("type"), f.uint("ext"));
        if kind == (Some(0), Some(0)) {
            self.frame(packet.index)?;
            if !Self::of_the_future(&f) {
                self.ensemble(&f, packet.index);
            }
            return Ok(());
        }
        self.advance(packet.index);
        if Self::of_the_future(&f) {
            return Ok(());
        }
        let changed = match kind {
            (Some(0), Some(1)) => self.subchannel_entry(&f),
            (Some(0), Some(2)) => self.service_entry(&f, packet.index),
            (Some(0), Some(3)) => self.packet_entry(&f),
            (Some(0), Some(17)) => self.programme_type(&f),
            (Some(1), _) => label_of(&f).is_some_and(|l| self.set_label(&f, l)),
            (Some(2), _) => self.long_label(&f),
            _ => false,
        };
        if changed {
            self.events.changed = true;
            self.resolve();
        }
        Ok(())
    }

    /// Whether an entry sets a bit that is reserved for future use: it means something else then
    /// (clause 5.2.2). The flags of FIG type 0 by table 3.
    fn of_the_future(f: &Fields<'_>) -> bool {
        let unused: &[&str] = match (f.uint("type"), f.uint("ext")) {
            (Some(0), Some(0 | 17)) => &["cn", "oe", "pd"],
            (Some(0), Some(1 | 3)) => &["oe", "pd"],
            (Some(0), Some(2)) => &["oe"],
            _ => &[],
        };
        unused.iter().any(|name| f.flag(name) == Some(true))
            || ["rfu", "rfu1", "rfu2"].iter().any(|n| f.get(n).is_some())
    }

    /// A frame begins at the soft bit `index`.
    fn frame(&mut self, index: u64) -> Result<()> {
        if self.start == Some(index) {
            return Ok(());
        }
        self.start = Some(index);
        let start = [Packet::new(index, PacketFlags::NONE, &[])?];
        let mut out = [Packet::EMPTY; 1];
        while self.clock.process(&start, &mut out)?.consumed == 0 {}
        self.quiet = self.quiet.saturating_add(1);
        if !self.complete && self.quiet > QUIET_FRAMES && self.is_whole() {
            self.complete = true;
            self.events.complete = true;
        }
        if self.quiet == QUIET_FRAMES + 1 && self.bound.is_some() {
            self.resolve();
        }
        Ok(())
    }

    /// The CIF count at the soft bit `index` of the FIC of the last frame.
    fn cif_at(&self, index: u64) -> Option<u64> {
        let into = index.checked_sub(self.start?)? / FIC_BLOCK;
        (self.counted).then(|| (self.clock.count() + into.min(CIFS_PER_FRAME as u64 - 1)) % COUNTS)
    }

    /// Puts the announced configuration into force when the CIF at `index` has reached it.
    fn advance(&mut self, index: u64) {
        let (Some((change, at)), Some(now)) = (self.announced, self.cif_at(index)) else {
            return;
        };
        if (now + COUNTS - at) % COUNTS >= COUNTS / 2 {
            return;
        }
        // Flag 1: the sub-channels change, flag 2: the services. Without an entry of the new
        // configuration the old one stays until the transmitter sends the new one as the current.
        if change & 1 != 0 && self.next.subs.as_ref().iter().any(|s| s[1] > 0) {
            core::mem::swap(&mut self.current.subs, &mut self.next.subs);
        }
        if change & 2 != 0 && self.next.used_services().next().is_some() {
            core::mem::swap(&mut self.current.services, &mut self.next.services);
            core::mem::swap(&mut self.current.components, &mut self.next.components);
            core::mem::swap(&mut self.current.round, &mut self.next.round);
            self.current.unreported = false;
            self.keep_programme_types();
        }
        self.next.clear();
        self.listing = None;
        self.announced = None;
        self.complete = false;
        self.quiet = 0;
        // The CIF `at` in the bits: from the first CIF of this frame, forwards or backwards.
        let ahead = (at + COUNTS - self.clock.count()) % COUNTS;
        let ahead = if ahead < COUNTS / 2 {
            ahead.cast_signed()
        } else {
            ahead.cast_signed() - COUNTS.cast_signed()
        };
        let frames = ahead.div_euclid(CIFS_PER_FRAME as i64);
        let cif = ahead.rem_euclid(CIFS_PER_FRAME as i64);
        let bits = frames * FRAME_BITS as i64 + FIC_FIELD.length as i64 + cif * CIF_BITS as i64;
        let first = self.start.unwrap_or(0).saturating_add_signed(bits);
        self.events.reconfigured = Some((first, at as u32));
        self.events.changed = true;
        self.resolve();
    }

    /// The services of the new configuration keep the programme types, which are not part of it.
    fn keep_programme_types(&mut self) {
        for s in self.current.services.as_mut() {
            let old = self.next.used_services().find(|o| o[1] == s[1]);
            if let (1, Some(old)) = (s[0], old) {
                s[3] = old[3];
            }
        }
    }

    /// FIG 0/0: the ensemble, the CIF count and the announcement.
    fn ensemble(&mut self, f: &Fields<'_>, index: u64) {
        let fields = (f.uint("eid"), f.uint("cif_high"), f.uint("cif_low"));
        let (Some(eid), Some(high), Some(low)) = fields else {
            return;
        };
        let (change, at) = (f.uint("change").unwrap_or(0), f.uint("occurrence"));
        if high >= CIF_COUNT_HIGH || low >= CIF_COUNT_LOW || at >= Some(CIF_COUNT_LOW) {
            return;
        }
        if self.eid != Some(eid) {
            if self.eid.is_some() {
                self.clear();
            }
            self.eid = Some(eid);
            self.events.changed = true;
        }
        self.clock.set_count(u64::from(high * CIF_COUNT_LOW + low));
        self.counted = true;
        self.advance(index);
        if change == 0 {
            // What an announcement without an effect has left behind.
            self.next.clear();
        }
        self.announced = at.filter(|_| change > 0).and_then(|at| {
            let ahead = (at + CIF_COUNT_LOW - low) % CIF_COUNT_LOW;
            let at = (self.clock.count() + u64::from(ahead)) % COUNTS;
            // An announcement that still stands in the frame of the change is over.
            (ahead > 0).then_some((change, at))
        });
    }

    /// The tables of the configuration that `f` belongs to.
    fn tables(&mut self, f: &Fields<'_>) -> &mut Tables<S> {
        if f.flag("cn") == Some(true) {
            &mut self.next
        } else {
            &mut self.current
        }
    }

    fn fresh(&mut self, f: &Fields<'_>, changed: bool) -> bool {
        // The next configuration is not in the table yet.
        let current = f.flag("cn") != Some(true);
        if changed && current {
            self.quiet = 0;
        }
        changed && current
    }

    /// FIG 0/1.
    fn subchannel_entry(&mut self, f: &Fields<'_>) -> bool {
        let (Some(id), Some(start)) = (f.uint("subchid"), f.uint("start_cu")) else {
            return false;
        };
        let (size, code) = if let Some(index) = f.uint("table_index") {
            // The table switch stands for a table of the future.
            let entry = UEP.get(index as usize);
            match (entry, f.get("table_switch")) {
                (Some(e), None) => (e.size.into(), index),
                // The sub-channel is there, but its size is not known.
                _ => (1, UNKNOWN_PROTECTION),
            }
        } else {
            match (f.uint("size_cu"), f.uint("option"), f.uint("level")) {
                (Some(size), Some(option @ 0..=1), Some(level @ 0..=3)) => {
                    (size, EEP + 4 * option + level)
                }
                (Some(size), Some(2..=7), Some(_)) => (size, UNKNOWN_PROTECTION),
                _ => return false,
            }
        };
        let new = [start, size, code];
        let old = self.tables(f).sub(id).copied();
        if size == 0 || old == Some(new) {
            return false;
        }
        if old.is_some() {
            // No announcement has told of it: the rest of the table is out of date as well.
            let tables = self.tables(f);
            tables.clear();
            self.complete &= f.flag("cn") == Some(true);
        }
        if let Some(slot) = self.tables(f).subs.as_mut().get_mut(id as usize) {
            *slot = new;
        }
        self.fresh(f, true)
    }

    /// FIG 0/2: a service with one of its components. All of them are in one group, so their texts
    /// follow each other with the same index.
    fn service_entry(&mut self, f: &Fields<'_>, index: u64) -> bool {
        let (Some(sid), Some(count)) = (f.uint("sid"), f.uint("components")) else {
            return false;
        };
        let begun = Listing {
            next: f.flag("cn") == Some(true),
            sid,
            index,
            count,
            come: 0,
        };
        let same = |l: &Listing| {
            (l.next, l.sid, l.index, l.count) == (begun.next, sid, index, count) && l.come < count
        };
        let mut list = self.listing.filter(same).unwrap_or(begun);
        let tables = self.tables(f);
        if list.come == 0 {
            let Some(new) = tables.service(sid, count) else {
                return false;
            };
            tables.unreported |= new;
        }
        if let Some(tmid) = f.uint("tmid") {
            list.come += 1;
            let (id, kind) = match tmid {
                0 => (f.uint("subchid"), f.uint("ascty")),
                1 => (f.uint("subchid"), f.uint("dscty")),
                3 => (f.uint("scid"), Some(0)),
                // Reserved: only its place in the list is known.
                _ => (Some(list.come), Some(0)),
            };
            if let (Some(id), Some(kind)) = (id, kind) {
                let flag = |name| u32::from(f.flag(name) == Some(true));
                let (primary, ca) = (flag("primary"), flag("ca"));
                tables.unreported |= tables.component([1, sid, tmid, id, kind, primary, ca, 1]);
            }
        }
        // In the middle of a list the service looks as if components were missing, so the change
        // counts from its end.
        let mut changed = false;
        if list.come >= count {
            changed = tables.end_list(sid) | core::mem::take(&mut tables.unreported);
        }
        self.listing = Some(list);
        self.fresh(f, changed)
    }

    /// FIG 0/3: the sub-channel of a component in packet mode; its place in the component is
    /// the type, as 1 + the sub-channel.
    fn packet_entry(&mut self, f: &Fields<'_>) -> bool {
        let (Some(scid), Some(sub)) = (f.uint("scid"), f.uint("subchid")) else {
            return false;
        };
        if sub >= SUBCHANNELS as u32 {
            return false;
        }
        let mut changed = false;
        for c in self.tables(f).components.as_mut() {
            if c[0] == 1 && c[2] == 3 && c[3] == scid && c[4] != sub + 1 {
                c[4] = sub + 1;
                changed = true;
            }
        }
        self.fresh(f, changed)
    }

    /// FIG 0/17.
    fn programme_type(&mut self, f: &Fields<'_>) -> bool {
        let (Some(sid), Some(pty @ 0..=31)) = (f.uint("sid"), f.uint("pty")) else {
            return false;
        };
        let services = self.current.services.as_mut().iter_mut();
        let mut of = services.filter(|s| s[0] == 1 && s[1] == sid);
        of.next()
            .is_some_and(|s| core::mem::replace(&mut s[3], pty + 1) != pty + 1)
    }

    /// The key of the label that `f` carries; the length is 0.
    fn key_of(f: &Fields<'_>) -> Option<LabelKey> {
        let (kind, id, scids) = match f.uint("ext")? {
            0 => (Named::Ensemble, f.uint("eid")?, 0),
            1 | 5 => (Named::Service, f.uint("sid")?, 0),
            4 => (Named::Component, f.uint("sid")?, f.uint("scids")?),
            _ => return None,
        };
        Some([0, kind as u32, id, scids, f.uint("type")?])
    }

    /// Stores a label; whether it is new.
    fn set_label(&mut self, f: &Fields<'_>, label: ([u8; DAB_LABEL_BYTES], usize)) -> bool {
        Self::key_of(f).is_some_and(|key| self.store_label(key, label))
    }

    fn store_label(&mut self, key: LabelKey, (text, len): ([u8; DAB_LABEL_BYTES], usize)) -> bool {
        let text_of = core::str::from_utf8(text.get(..len).unwrap_or_default());
        let len = text_of.map_or(0, |t| t.trim_end().len());
        let key = [len as u32 + 1, key[1], key[2], key[3], key[4]];
        let Some(at) = self.label_slot(&key) else {
            return false;
        };
        let slots = (self.keys.as_mut().get_mut(at)).zip(self.texts.as_mut().get_mut(at));
        let Some((k, t)) = slots else { return false };
        let stored: &mut [u8] = t.as_flattened_mut();
        let known = k[0] > 0 && k.get(1..4) == key.get(1..4);
        // A label of FIG type 1 beside one of type 2 is for receivers with few characters.
        if known && k[4] > key[4] {
            return false;
        }
        let same = known && k[0] == key[0] && stored.get(..len) == text.get(..len);
        *k = key;
        stored.copy_from_slice(&text);
        !same
    }

    /// The place of a label: its own, a free one, or that of a service that is gone.
    fn label_slot(&self, key: &LabelKey) -> Option<usize> {
        let keys = self.keys.as_ref();
        let own = |k: &LabelKey| k[0] == 0 || k.get(1..4) == key.get(1..4);
        let listed = |sid| {
            let services = [&self.current, &self.next];
            (services.iter()).any(|t| t.used_services().any(|s| s[1] == sid))
        };
        let gone = |k: &LabelKey| k[1] != Named::Ensemble as u32 && !listed(k[2]);
        keys.iter()
            .position(own)
            .or_else(|| keys.iter().position(gone))
    }

    fn label(&self, kind: Named, id: u32, scids: u32) -> &str {
        let mut slots = self.keys.as_ref().iter().zip(self.texts.as_ref());
        let found = slots.find(|(k, _)| k[0] > 0 && (k[1], k[2], k[3]) == (kind as u32, id, scids));
        found
            .and_then(|(k, t)| t.as_flattened().get(..k[0] as usize - 1))
            .and_then(|t| core::str::from_utf8(t).ok())
            .unwrap_or_default()
    }

    /// FIG type 2: a whole label, or a segment of one.
    fn long_label(&mut self, f: &Fields<'_>) -> bool {
        if let Some(label) = label_of(f) {
            return self.set_label(f, label);
        }
        let fields = (Self::key_of(f), f.uint("toggle"), f.uint("segment"));
        let (Some(key), Some(toggle), Some(segment)) = fields else {
            return false;
        };
        let same = |p: &Parts| p.key == key && p.toggle == toggle;
        let of = |parts: &[Option<Parts>]| parts.iter().position(|p| p.as_ref().is_some_and(same));
        if segment == 0 {
            let (Some(last @ 0..=7), Some(ucs2)) = (f.uint("last_segment"), f.flag("ucs2")) else {
                return false;
            };
            if of(&self.parts).is_none() {
                // The place of the label before the toggle, a free one, or the oldest one.
                let old = |p: &Option<Parts>| p.as_ref().is_some_and(|p| p.key == key);
                let at = (self.parts.iter().position(old))
                    .or_else(|| self.parts.iter().position(Option::is_none))
                    .unwrap_or(0);
                if let Some(rest) = self.parts.get_mut(at..) {
                    rest.rotate_left(1);
                }
                let [.., place] = &mut self.parts;
                *place = Some(Parts {
                    key,
                    toggle,
                    last,
                    ucs2,
                    seen: 0,
                    bytes: [[0; 32]; 8],
                    lens: [0; 8],
                });
            }
        }
        let Some(place) = of(&self.parts).and_then(|at| self.parts.get_mut(at)) else {
            return false;
        };
        let Some(p) = place.as_mut() else {
            return false;
        };
        let slot = p.bytes.get_mut(segment as usize);
        let (Some(slot), Some(len)) = (slot, p.lens.get_mut(segment as usize)) else {
            return false;
        };
        let (mut digits, mut high) = (0usize, 0);
        f.text("part", &mut |c| {
            let digit = c.to_digit(16).unwrap_or(0) as u8;
            if digits.is_multiple_of(2) {
                high = digit << 4;
            } else if let Some(b) = slot.get_mut(digits / 2) {
                *b = high | digit;
            }
            digits += 1;
        });
        *len = (digits / 2).min(slot.len());
        p.seen |= 1 << segment;
        let all = (2u32 << p.last) - 1;
        if p.seen & all != all {
            return false;
        }
        let label = p.label();
        *place = None;
        self.store_label(key, label)
    }

    /// The sub-channel of an audio component with a known coding.
    fn subchannel(&self, sid: u32, c: &Component) -> Option<DabSubchannel> {
        let &[start_cu, size_cu, code] = self.current.sub(c[3])?;
        let protection = match code.checked_sub(EEP) {
            None => DabProtection::Uep(code as u8),
            Some(i) => DabProtection::Eep(*EepProfile::ALL.get(i as usize)?),
        };
        let audio = match c[4] {
            0 => DabAudio::Mp2,
            63 => DabAudio::Aac,
            _ => return None,
        };
        let sub = DabSubchannel {
            sid,
            subchid: c[3] as u8,
            start_cu,
            size_cu,
            protection,
            audio,
        };
        (sub.puncture().is_ok() && sub.field().is_ok()).then_some(sub)
    }

    /// The audio of the service `sid` for a selection. It waits for the whole list of the components
    /// and for the sub-channel of the primary one, so that no other one comes before it.
    fn choose(&self, sid: u32) -> Option<DabSubchannel> {
        let service = self.current.used_services().find(|s| s[1] == sid)?;
        let components = || self.current.used_components(sid);
        let audio = |c: &Component| c[2] == 0 && c[6] == 0 && matches!(c[4], 0 | 63);
        let waits = |c: &Component| c[5] == 1 && audio(c) && self.current.sub(c[3]).is_none();
        if components().count() < service[2] as usize || components().any(waits) {
            return None;
        }
        self.audio(sid).next()
    }

    /// Looks the selected service up again.
    fn resolve(&mut self) {
        let label = self.want_label.get(..self.want_len).unwrap_or_default();
        let listed = |sid: &u32| self.current.used_services().any(|s| s[1] == *sid);
        let found = match self.want_id.or(self.bound.filter(listed)) {
            Some(sid) => self.choose(sid),
            None if label.is_empty() => None,
            // The table may be filling again: the service comes back. Another one gets its turn
            // when nothing new has come for some frames.
            None if self.bound.is_some() && self.quiet <= QUIET_FRAMES => None,
            None => {
                let named = self.services().filter(|s| s.label.as_bytes() == label);
                named.map(|s| s.sid).find_map(|sid| self.choose(sid))
            }
        };
        if let (None, Some(s)) = (self.want_id, found) {
            self.bound = Some(s.sid);
        }
        if found != self.selected {
            self.selected = found;
            self.events.selected = true;
        }
    }

    /// Every service has its label, its components and their sub-channels.
    fn is_whole(&self) -> bool {
        let services = || self.current.used_services();
        !self.ensemble_label().is_empty()
            && services().next().is_some()
            && services().all(|s| {
                let components = || self.current.used_components(s[1]);
                let placed = |c: &Component| match c[2] {
                    2 => true,
                    3 => c[4] > 0,
                    _ => self.current.sub(c[3]).is_some(),
                };
                !self.label(Named::Service, s[1], 0).is_empty()
                    && components().count() == s[2] as usize
                    && components().all(placed)
            })
    }
}
