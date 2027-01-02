//! `DabService` on texts written by hand: what a transmitter or a bad reception can do to the
//! table beside the announced change that the suite runs from samples.
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::fmt::Write;

use common::VecStorage;
use sdrk_blocks::{DabEvent, DabProtection, DabService, Packet, PacketFlags};
use sdrk_proto::dab::{EepProfile, FRAME_BITS};

/// A table with the texts of its frames.
struct Feed {
    table: DabService<VecStorage>,
    frame: u64,
    events: Vec<DabEvent>,
}

impl Feed {
    #[allow(
        clippy::large_stack_frames,
        reason = "the unoptimised temporaries of the constructor; the real frame is small"
    )]
    fn new() -> Self {
        Self {
            table: DabService::new(&mut VecStorage).unwrap(),
            frame: 0,
            events: Vec::new(),
        }
    }

    /// A text in the FIC block `block` of the frame.
    fn at(&mut self, block: u64, text: &str) {
        let index = self.frame * FRAME_BITS as u64 + block * 2304;
        let packet = Packet::new(index, PacketFlags::CRC_OK, text.as_bytes()).unwrap();
        self.table.update(&packet).unwrap();
        self.events
            .extend(std::iter::from_fn(|| self.table.next_event()));
    }

    fn put(&mut self, text: &str) {
        self.at(0, text);
    }

    /// FIG 0/0 of the CIF count `high`, `low`; `change` with the occurrence count.
    fn ensemble(&mut self, high: u32, low: u32, change: Option<(u32, u32)>) {
        let (flags, at) = change.map_or((0, String::new()), |(flags, at)| {
            (flags, format!(",\"occurrence\":{at}"))
        });
        self.put(&format!(
            "{{\"type\":0,\"len\":5,\"cn\":false,\"oe\":false,\"pd\":false,\"ext\":0,\"eid\":4284,\
             \"change\":{flags},\"alarm\":false,\"cif_high\":{high},\"cif_low\":{low}{at}}}"
        ));
    }

    fn sub(&mut self, cn: bool, id: u32, start: u32) {
        self.put(&sub(cn, id, start));
    }

    /// A service with its components `(sub-channel, primary, ca)`, all DAB+.
    fn service(&mut self, cn: bool, sid: u32, components: &[(u32, bool, bool)]) {
        for text in service(cn, sid, components) {
            self.put(&text);
        }
    }

    fn label(&mut self, fig: u32, sid: u32, label: &str) {
        let head = if fig == 1 {
            "\"charset\":0"
        } else {
            "\"toggle\":0,\"segment\":0"
        };
        self.put(&format!(
            "{{\"type\":{fig},\"len\":21,{head},\"ext\":1,\"sid\":{sid},\"label\":\"{label}\"}}"
        ));
    }

    fn sids(&self) -> Vec<u32> {
        self.table.services().map(|s| s.sid).collect()
    }

    fn selected(&self) -> Option<u8> {
        self.table.selected().map(|s| s.subchid)
    }

    /// The sub-channels of the events `Selected` since the last call.
    fn selections(&mut self) -> Vec<Option<u8>> {
        let chosen = |e| match e {
            DabEvent::Selected(s) => Some(s.map(|s| s.subchid)),
            _ => None,
        };
        self.events.drain(..).filter_map(chosen).collect()
    }
}

fn sub(cn: bool, id: u32, start: u32) -> String {
    format!(
        "{{\"type\":0,\"len\":5,\"cn\":{cn},\"oe\":false,\"pd\":false,\"ext\":1,\"subchid\":{id},\
         \"start_cu\":{start},\"long\":true,\"option\":0,\"level\":2,\"size_cu\":72}}"
    )
}

fn service(cn: bool, sid: u32, components: &[(u32, bool, bool)]) -> Vec<String> {
    let text = |&(sub, primary, ca): &(u32, bool, bool)| {
        format!(
            "{{\"type\":0,\"len\":6,\"cn\":{cn},\"oe\":false,\"pd\":false,\"ext\":2,\"sid\":{sid},\
             \"caid\":0,\"components\":{},\"tmid\":0,\"ascty\":63,\"subchid\":{sub},\
             \"primary\":{primary},\"ca\":{ca}}}",
            components.len()
        )
    };
    components.iter().map(text).collect()
}

const A: u32 = 0xD210;
const B: u32 = 0xD220;
const ONE: fn(u32) -> [(u32, bool, bool); 1] = |sub| [(sub, true, false)];

#[test]
fn a_cif_count_out_of_range_is_ignored() {
    let mut f = Feed::new();
    f.ensemble(0, 255, Some((3, 0)));
    f.ensemble(20, 0, None);
    f.ensemble(0, 1, Some((3, 250)));
    assert_eq!((f.table.cif_count(), f.table.ensemble_id()), (None, None));
    f.ensemble(19, 249, Some((3, 249)));
    assert_eq!(
        (f.table.cif_count(), f.table.announced()),
        (Some(4999), None)
    );
}

#[test]
fn a_long_label_goes_before_a_short_one() {
    let mut f = Feed::new();
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.label(1, A, "Radiofono");
    f.table.select_label("Ραδιόφωνο").unwrap();
    f.label(2, A, "Ραδιόφωνο  ");
    assert_eq!(f.selections(), [Some(5)]);
    for _ in 0..3 {
        f.label(1, A, "Radiofono");
        f.label(2, A, "Ραδιόφωνο");
    }
    assert!(f.events.is_empty(), "{:?}", f.events);
    assert_eq!(f.table.services().next().unwrap().label, "Ραδιόφωνο");
}

#[test]
fn a_service_chosen_by_its_label_stays_when_the_label_changes() {
    let mut f = Feed::new();
    f.ensemble(0, 0, None);
    f.sub(false, 5, 54);
    f.sub(false, 6, 126);
    f.service(false, A, &ONE(5));
    f.service(false, B, &ONE(6));
    f.table.select_label("Radiofono").unwrap();
    f.label(1, A, "Radiofono");
    f.label(2, A, "Ραδιόφωνο");
    f.label(1, B, "Radiofono");
    assert_eq!((f.selections(), f.selected()), (vec![Some(5)], Some(5)));
    // An unannounced change empties the table; the service is found again without its first label.
    f.sub(false, 5, 60);
    f.sub(false, 6, 132);
    f.service(false, B, &ONE(6));
    f.service(false, A, &ONE(5));
    assert_eq!(f.selections(), [None, Some(5)]);
    // Without it the other service with the label gets its turn.
    f.sub(false, 5, 66);
    f.sub(false, 6, 138);
    f.service(false, B, &ONE(6));
    for _ in 0..3 {
        f.frame += 1;
        f.at(1, "{\"type\":7}");
    }
    assert_eq!(f.selections(), [None]);
    for _ in 0..3 {
        f.frame += 1;
        f.at(1, "{\"type\":7}");
    }
    assert_eq!(f.selections(), [Some(6)]);
}

#[test]
fn a_list_in_progress_does_not_end_the_selection() {
    let mut f = Feed::new();
    f.sub(false, 5, 54);
    f.sub(false, 6, 126);
    f.table.select_id(A);
    f.service(false, A, &ONE(5));
    f.service(false, A, &[(5, true, false), (6, false, false)]);
    assert_eq!(f.selections(), [Some(5)]);
    // The last text of the list changes nothing; the first one does.
    f.service(false, A, &[(5, true, true), (6, false, false)]);
    assert_eq!(f.selections(), [Some(6)]);
    // The list of the next configuration does not take the change of a list that was cut short.
    f.put(&service(false, A, &[(5, true, false), (6, false, false)])[0]);
    f.service(true, B, &ONE(5));
    f.service(false, A, &[(5, true, false), (6, false, false)]);
    assert_eq!(f.selections(), [Some(5)]);
}

#[test]
fn a_primary_component_with_an_unknown_protection_is_not_waited_for() {
    for of_the_future in [
        sub(false, 5, 54).replace("\"option\":0", "\"option\":2"),
        "{\"type\":0,\"len\":4,\"cn\":false,\"oe\":false,\"pd\":false,\"ext\":1,\"subchid\":5,\
          \"start_cu\":54,\"long\":false,\"table_switch\":1,\"table_index\":3}"
            .into(),
    ] {
        let mut f = Feed::new();
        f.table.select_id(A);
        f.sub(false, 6, 126);
        f.service(false, A, &[(5, true, false), (6, false, false)]);
        assert_eq!(f.selected(), None);
        f.put(&of_the_future);
        assert_eq!(f.selected(), Some(6), "{of_the_future}");
    }
}

#[test]
fn numbers_out_of_range_are_ignored() {
    let mut f = Feed::new();
    f.service(false, A, &ONE(5));
    let head = "\"len\":5,\"cn\":false,\"oe\":false,\"pd\":false";
    let max = u32::MAX;
    for last in [8, 31, 40] {
        f.put(&format!(
            "{{\"type\":2,\"len\":5,\"toggle\":0,\"segment\":0,\"ext\":1,\"sid\":{A},\"ucs2\":false,\
             \"last_segment\":{last},\"part\":\"\"}}"
        ));
    }
    f.put(&format!(
        "{{\"type\":0,{head},\"ext\":17,\"sid\":{A},\"dynamic\":false,\"pty\":{max}}}"
    ));
    f.put(&format!(
        "{{\"type\":0,{head},\"ext\":2,\"sid\":{B},\"components\":1,\"tmid\":3,\"scid\":1,\
         \"primary\":true,\"ca\":false}}"
    ));
    f.put(&format!(
        "{{\"type\":0,{head},\"ext\":3,\"scid\":1,\"subchid\":{max}}}"
    ));
    f.put(&sub(false, 5, 54).replace("\"level\":2", &format!("\"level\":{max}")));
    assert_eq!(f.table.services().next().unwrap().programme_type, None);
    assert_eq!(f.table.audio(A).count(), 0);
    f.sub(false, 5, 54);
    let mut s = f.table.audio(A).next().unwrap();
    s.size_cu = u32::MAX;
    for p in EepProfile::ALL {
        s.protection = DabProtection::Eep(p);
        assert!(s.kbps() > 0);
    }
}

#[test]
fn a_component_under_access_control_is_not_selected() {
    let mut f = Feed::new();
    f.sub(false, 5, 54);
    f.sub(false, 6, 126);
    f.table.select_id(A);
    f.service(false, A, &[(5, true, true)]);
    assert_eq!((f.selected(), f.table.audio(A).count()), (None, 0));
    f.service(false, A, &[(5, true, true), (6, false, false)]);
    assert_eq!(f.selected(), Some(6));
}

#[test]
fn the_primary_component_is_waited_for() {
    let mut f = Feed::new();
    f.table.select_id(A);
    f.sub(false, 6, 126);
    f.service(false, A, &[(6, false, false), (5, true, false)]);
    assert_eq!(f.selected(), None);
    f.sub(false, 5, 54);
    assert_eq!(f.selections(), [Some(5)]);
}

#[test]
fn a_list_of_components_replaces_the_one_before() {
    let mut f = Feed::new();
    f.table.select_id(A);
    f.sub(false, 5, 54);
    f.sub(false, 6, 126);
    f.service(false, A, &ONE(5));
    f.service(false, B, &ONE(6));
    f.service(false, A, &ONE(6));
    assert_eq!(f.selections(), [Some(5), Some(6)]);
    let audio: Vec<u8> = f.table.audio(A).map(|a| a.subchid).collect();
    assert_eq!(audio, [6]);
    assert_eq!(f.table.audio(B).count(), 1);
    // A list cut short by a lost block takes out nothing.
    let texts = service(false, A, &[(5, true, false), (6, false, false)]);
    f.put(&texts[0]);
    assert_eq!(f.table.audio(A).count(), 2);
    f.frame += 1;
    f.put(&texts[0]);
    f.put(&texts[1]);
    assert_eq!(f.table.audio(A).count(), 2);
}

#[test]
fn a_service_that_is_not_sent_any_more_leaves_the_table() {
    let mut f = Feed::new();
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.service(false, B, &ONE(5));
    for _ in 0..240 {
        f.service(false, A, &ONE(5));
    }
    assert_eq!(f.sids(), [A, B]);
    for _ in 0..20 {
        f.service(false, A, &ONE(5));
    }
    assert_eq!(f.sids(), [A]);
    assert_eq!(f.table.audio(B).count(), 0);
}

#[test]
fn a_withdrawn_announcement_leaves_nothing_for_the_next_one() {
    let mut f = Feed::new();
    f.ensemble(0, 0, None);
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.frame += 1;
    f.ensemble(0, 4, Some((3, 100)));
    f.sub(true, 5, 54);
    f.service(true, B, &ONE(5));
    f.frame += 1;
    f.ensemble(0, 8, None);
    f.frame += 1;
    f.ensemble(0, 12, Some((3, 16)));
    f.sub(true, 6, 126);
    f.service(true, A, &ONE(6));
    f.frame += 1;
    f.ensemble(0, 16, None);
    assert_eq!(f.sids(), [A]);
    assert_eq!(f.table.audio(A).next().unwrap().subchid, 6);
}

#[test]
fn an_announcement_without_its_configuration_keeps_the_table() {
    let mut f = Feed::new();
    f.ensemble(0, 0, Some((3, 4)));
    f.table.select_id(A);
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    assert_eq!(f.selections(), [Some(5)]);
    f.frame += 1;
    f.ensemble(0, 4, None);
    assert!(
        matches!(f.events[0], DabEvent::Reconfigured { cif: 4, .. }),
        "{:?}",
        f.events
    );
    assert_eq!((f.selections(), f.selected()), (vec![], Some(5)));
}

#[test]
fn entries_with_bits_of_the_future_are_ignored() {
    let mut f = Feed::new();
    f.put(&sub(false, 5, 54).replace("\"oe\":false", "\"oe\":true"));
    f.service(false, A, &ONE(5));
    assert_eq!(f.table.audio(A).count(), 0);
    let pty = |rfu: &str| {
        format!(
            "{{\"type\":0,\"len\":5,\"cn\":false,\"oe\":false,\"pd\":false,\"ext\":17,\
             \"sid\":{A},\"dynamic\":false{rfu},\"pty\":3}}"
        )
    };
    f.put(&pty(",\"rfu2\":1"));
    assert_eq!(f.table.services().next().unwrap().programme_type, None);
    f.put(&pty(""));
    assert_eq!(f.table.services().next().unwrap().programme_type, Some(3));
}

#[test]
fn the_count_goes_on_over_a_frame_without_its_first_block() {
    let mut f = Feed::new();
    f.table.select_id(A);
    f.ensemble(0, 0, Some((3, 8)));
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.sub(true, 5, 126);
    f.service(true, A, &ONE(5));
    f.selections();
    f.frame += 2;
    // The first block of the frame of the change is lost; there is no text for the frame itself.
    f.at(1, &sub(false, 5, 126));
    assert_eq!(f.table.cif_count(), Some(8));
    let index = 2 * FRAME_BITS as u64 + 9216;
    assert_eq!(f.events[0], DabEvent::Reconfigured { index, cif: 8 });
    assert_eq!(f.selections(), [Some(5)]);
    assert_eq!(f.table.selected().unwrap().start_cu, 126);
}

#[test]
fn labels_of_services_that_are_gone_make_room() {
    let mut f = Feed::new();
    for sid in 1..=200 {
        f.label(1, sid, "old");
    }
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.label(1, A, "new");
    assert_eq!(f.table.services().next().unwrap().label, "new");
}

#[test]
fn labels_in_parts_may_come_interleaved() {
    let mut f = Feed::new();
    f.sub(false, 5, 54);
    for sid in [A, B] {
        f.service(false, sid, &ONE(5));
    }
    let part = |sid: u32, segment: u32, text: &str| {
        let first = ["\"ucs2\":false,\"last_segment\":1,", ""][segment as usize];
        let hex = text.bytes().fold(String::new(), |mut hex, b| {
            write!(hex, "{b:02x}").unwrap();
            hex
        });
        format!(
            "{{\"type\":2,\"len\":9,\"toggle\":0,\"segment\":{segment},\"ext\":1,\"sid\":{sid},\
             {first}\"part\":\"{hex}\"}}"
        )
    };
    for text in [
        part(A, 0, "Radio "),
        part(B, 0, "Kultur "),
        part(A, 1, "Eins"),
        part(B, 1, "Zwei"),
    ] {
        f.put(&text);
    }
    let labels: Vec<&str> = f.table.services().map(|s| s.label).collect();
    assert_eq!(labels, ["Radio Eins", "Kultur Zwei"]);
}

#[test]
fn another_ensemble_and_a_reset_empty_the_table() {
    let mut f = Feed::new();
    f.ensemble(0, 0, None);
    f.table.select_id(A);
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.events.clear();
    let other = "{\"type\":0,\"len\":5,\"cn\":false,\"oe\":false,\"pd\":false,\"ext\":0,\"eid\":7,\
                 \"change\":0,\"alarm\":false,\"cif_high\":0,\"cif_low\":4}";
    f.frame += 1;
    f.put(other);
    assert_eq!((f.selections(), f.sids()), (vec![None], vec![]));
    f.sub(false, 5, 54);
    f.service(false, A, &ONE(5));
    f.table.reset();
    assert_eq!(f.table.next_event(), Some(DabEvent::Selected(None)));
    assert_eq!((f.table.next_event(), f.table.cif_count()), (None, None));
}
