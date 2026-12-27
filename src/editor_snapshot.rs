//! Offscreen renders of the real editor code: no window, GPU or host. Tests use them for layout
//! checks, and the ignored `render_ui` writes PNGs (`docs/neural-track-ui.png` among them).

use super::tests::{demo_telemetry, demo_tracks, StubGui};
use super::*;
use egui::epaint::{ClippedShape, ImageData, Primitive};
use egui::{Event, RawInput, Shape, TextureId};
use std::path::Path;

struct Offscreen {
    ctx: egui::Context,
    gui: Arc<StubGui>,
    p: NeuralTrackParams,
    t: Telemetry,
    reference: ReferenceTarget,
    spectrum: Spectrum,
    spec_in: Spectrum,
    scope: Vectorscope,
    meters: Meters,
    tracks: Vec<Reading>,
    scale: f32,
    time: f64,
    atlas: egui::ColorImage,
    shapes: Vec<ClippedShape>,
}

impl Offscreen {
    fn new(scale: f32, t: Telemetry) -> Self {
        let ctx = egui::Context::default();
        style(&ctx);
        Self {
            ctx,
            gui: Arc::new(StubGui::default()),
            p: NeuralTrackParams::default(),
            t,
            reference: ReferenceTarget::default(),
            spectrum: Spectrum::new(),
            spec_in: Spectrum::new(),
            scope: Vectorscope::new(),
            meters: Meters::new(),
            tracks: demo_tracks(),
            scale,
            time: 0.0,
            atlas: egui::ColorImage::filled([1, 1], Color32::WHITE),
            shapes: Vec::new(),
        }
    }

    /// Let the meters and spectra settle on the telemetry, then draw. Hit testing uses the previous
    /// pass, so the first frame only registers widgets.
    fn settle(&mut self) {
        self.spectrum.update(&self.t, 0.05);
        self.spec_in.update_input(&self.t, 0.05);
        for _ in 0..40 {
            self.scope.update(&self.t, 0.05);
            self.meters.step(
                amp_db(load(&self.t.peak_in)),
                amp_db(load(&self.t.peak_out)),
                amp_db(load(&self.t.limiter_gain)),
                0.05,
            );
        }
        self.frame(vec![]);
        self.frame(vec![]);
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 1.0 / 60.0;
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, base_size())),
            time: Some(self.time),
            focused: true,
            events,
            ..Default::default()
        };
        input.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(self.scale);
        let gui = GuiContext::new(self.gui.clone());
        let setter = gui.param_setter();
        let mut out = self.ctx.run_ui(input, |ui| {
            frame(
                ui, &self.p, &self.t, &self.reference, &setter, &self.spectrum, &self.spec_in,
                &self.scope, &self.meters, &self.tracks,
            );
        });
        let set = std::mem::take(&mut out.textures_delta.set);
        for (id, delta) in set.into_iter().flat_map(|(id, ds)| ds.into_iter().map(move |d| (id, d))) {
            assert_eq!(id, TextureId::default(), "the editor only draws from the font atlas");
            let ImageData::Color(img) = delta.image;
            match delta.pos {
                None => self.atlas = (*img).clone(),
                Some([x, y]) => {
                    for row in 0..img.size[1] {
                        let at = (y + row) * self.atlas.size[0] + x;
                        self.atlas.pixels[at..at + img.size[0]]
                            .copy_from_slice(&img.pixels[row * img.size[0]..(row + 1) * img.size[0]]);
                    }
                }
            }
        }
        self.shapes = out.shapes;
    }

    fn hover(&mut self, pos: Pos2) {
        self.frame(vec![Event::PointerMoved(pos)]);
        self.frame(vec![]);
    }

    /// Every control that takes clicks or drags: id and hit rect.
    fn controls(&self) -> Vec<(egui::Id, Rect)> {
        self.ctx.viewport(|v| {
            let widgets = v.prev_pass.widgets.layers().flat_map(|(_, w)| w);
            widgets.filter(|w| w.sense.interactive()).map(|w| (w.id, w.rect)).collect()
        })
    }

    /// Every drawn string: its text, ink box, clip rect, smallest font size and whether it was cut
    /// short with an ellipsis.
    fn texts(&self) -> Vec<(String, Rect, Rect, f32, bool)> {
        fn walk(shape: &Shape, clip: Rect, out: &mut Vec<(String, Rect, Rect, f32, bool)>) {
            match shape {
                Shape::Vec(v) => v.iter().for_each(|s| walk(s, clip, out)),
                Shape::Text(t) if !t.galley.text().is_empty() => {
                    let size = t.galley.job.sections.iter().map(|s| s.format.font_id.size).fold(f32::MAX, f32::min);
                    let ink = t.galley.mesh_bounds.translate(t.pos.to_vec2());
                    out.push((t.galley.text().to_owned(), ink, clip, size, t.galley.elided));
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        self.shapes.iter().for_each(|s| walk(&s.shape, s.clip_rect, &mut out));
        out
    }

    fn save(&self, path: &Path) {
        let (w, h, rgb) = self.rgb();
        let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut png = png::Encoder::new(file, w as u32, h as u32);
        png.set_color(png::ColorType::Rgb);
        png.set_compression(png::Compression::High);
        png.write_header().unwrap().write_image_data(&rgb).unwrap();
    }

    /// Rasterises like egui's GL backend: gamma-space premultiplied blending, bilinear atlas.
    fn rgb(&self) -> (usize, usize, Vec<u8>) {
        let (w, h) = ((SIZE.0 as f32 * self.scale) as usize, (SIZE.1 as f32 * self.scale) as usize);
        let prims = self.ctx.tessellate(self.shapes.clone(), self.scale);
        let mut bytes = vec![0u8; w * h * 3];
        let rows = 16;
        // Short bands dealt round-robin, so the threads finish together
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let mut jobs: Vec<Vec<(usize, &mut [u8])>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, band) in bytes.chunks_mut(rows * w * 3).enumerate() {
            jobs[i % workers].push((i * rows, band));
        }
        std::thread::scope(|s| {
            for job in jobs {
                let prims = &prims;
                s.spawn(move || {
                    for (y, band) in job {
                        self.raster_band(prims, w, y, band);
                    }
                });
            }
        });
        (w, h, bytes)
    }

    fn raster_band(&self, prims: &[egui::ClippedPrimitive], w: usize, top: usize, band: &mut [u8]) {
        let h = band.len() / (w * 3);
        let mut px = vec![[0.0f32; 3]; w * h];
        let [tw, th] = self.atlas.size;
        let texel = |x: isize, y: isize| {
            let x = x.clamp(0, tw as isize - 1) as usize;
            let y = y.clamp(0, th as isize - 1) as usize;
            self.atlas.pixels[y * tw + x].to_array().map(|c| c as f32 / 255.0)
        };
        let band_rect = Rect::from_min_size(pos2(0.0, top as f32), vec2(w as f32, h as f32));
        for prim in prims {
            let Primitive::Mesh(mesh) = &prim.primitive else { continue };
            let clip = (prim.clip_rect * self.scale).intersect(band_rect);
            for tri in mesh.indices.as_chunks::<3>().0 {
                let v = [0, 1, 2].map(|i| mesh.vertices[tri[i] as usize]);
                let p = v.map(|v| v.pos * self.scale);
                let b = Rect::from_points(&p).intersect(clip);
                // Endpoints in a fixed order, so both triangles on a shared edge round the same way
                let edge = |a: Pos2, b: Pos2, x: f32, y: f32| {
                    let flip = (a.x, a.y) > (b.x, b.y);
                    let (a, b) = if flip { (b, a) } else { (a, b) };
                    let e = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
                    if flip { -e } else { e }
                };
                let area = edge(p[0], p[1], p[2].x, p[2].y);
                if !b.is_positive() || area.abs() < 1e-9 {
                    continue;
                }
                // A pixel centre on a shared edge belongs to one of the two triangles only
                let owns = [0, 1, 2].map(|i| {
                    let d = (p[(i + 2) % 3] - p[(i + 1) % 3]) * area.signum();
                    d.y < 0.0 || (d.y == 0.0 && d.x > 0.0)
                });
                let solid = v.iter().all(|x| x.uv == v[0].uv);
                let flat = texel((v[0].uv.x * tw as f32) as isize, (v[0].uv.y * th as f32) as isize);
                let colors = v.map(|v| v.color.to_array().map(|c| c as f32 / 255.0));
                for y in b.top() as usize..(b.bottom().ceil() as usize).min(top + h) {
                    for x in b.left() as usize..(b.right().ceil() as usize).min(w) {
                        let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                        let k = [
                            edge(p[1], p[2], cx, cy) / area,
                            edge(p[2], p[0], cx, cy) / area,
                            edge(p[0], p[1], cx, cy) / area,
                        ];
                        let out = k[0] < 0.0 || k[1] < 0.0 || k[2] < 0.0;
                        let shared = (0..3).any(|i| k[i] == 0.0 && !owns[i]);
                        if out || shared || !clip.contains(pos2(cx, cy)) {
                            continue;
                        }
                        let tex = if solid {
                            flat
                        } else {
                            let u = (k[0] * v[0].uv.x + k[1] * v[1].uv.x + k[2] * v[2].uv.x) * tw as f32 - 0.5;
                            let t = (k[0] * v[0].uv.y + k[1] * v[1].uv.y + k[2] * v[2].uv.y) * th as f32 - 0.5;
                            let (fu, ft) = (u - u.floor(), t - t.floor());
                            let (iu, it) = (u.floor() as isize, t.floor() as isize);
                            let q = [texel(iu, it), texel(iu + 1, it), texel(iu, it + 1), texel(iu + 1, it + 1)];
                            std::array::from_fn(|c| {
                                (q[0][c] * (1.0 - fu) + q[1][c] * fu) * (1.0 - ft) + (q[2][c] * (1.0 - fu) + q[3][c] * fu) * ft
                            })
                        };
                        let src: [f32; 4] = std::array::from_fn(|c| {
                            tex[c] * (k[0] * colors[0][c] + k[1] * colors[1][c] + k[2] * colors[2][c])
                        });
                        let dst = &mut px[(y - top) * w + x];
                        for c in 0..3 {
                            dst[c] = src[c] + dst[c] * (1.0 - src[3]);
                        }
                    }
                }
            }
        }
        for (out, c) in band.iter_mut().zip(px.iter().flatten()) {
            *out = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

fn on(param: &BoolParam, value: bool) {
    // SAFETY: the caller owns the parameter for the whole call.
    unsafe { param.as_ptr()._internal_set_normalized_value(f32::from(u8::from(value))) };
}

type Setup = fn(&mut Offscreen);

/// Every state the editor has to stay readable in.
const STATES: [(&str, Setup); 18] = [
    ("showcase", showcase),
    ("playing", |_| {}),
    ("idle", |s| {
        s.t = Telemetry::default();
        s.tracks.clear();
    }),
    ("assistant-off", |s| on(&s.p.ai_assist, false)),
    ("bypass", |s| on(&s.p.bypass, true)),
    ("bypass-eq", |s| on(&s.p.bypass_eq, true)),
    ("bypass-dyn", |s| on(&s.p.bypass_dyn, true)),
    ("bypass-img", |s| on(&s.p.bypass_img, true)),
    ("bypass-max", |s| on(&s.p.bypass_max, true)),
    ("clip", |s| {
        s.t.peak_in.store(1.2, Ordering::Relaxed);
        s.t.peak_out.store(1.0, Ordering::Relaxed);
        s.t.true_peak.store(1.1, Ordering::Relaxed);
        s.t.limiter_gain.store(0.25, Ordering::Relaxed);
    }),
    ("long-findings", |s| {
        for (k, band) in [1u32, 8, 8, 9].into_iter().enumerate() {
            let code = if k == 1 { Code::BandExcess } else { Code::BandShort };
            s.t.mix_codes[k].store((code as u32) << 8 | band, Ordering::Relaxed);
            s.t.mix_values[k].store(if k == 1 { 28.8 } else { -28.8 }, Ordering::Relaxed);
        }
    }),
    ("learning", |s| {
        on(&s.p.ai_hold, true);
        s.t.learn_progress.store(0.42, Ordering::Relaxed);
    }),
    ("held", |s| {
        on(&s.p.ai_hold, true);
        s.t.learn_progress.store(1.0, Ordering::Relaxed);
    }),
    ("target-unreachable", |s| s.t.target_unreachable.store(1.0, Ordering::Relaxed)),
    ("gain-match", |s| on(&s.p.gain_match, true)),
    ("reference-loaded", |s| {
        *s.p.reference.lock().unwrap() = crate::encode_reference("a master.wav", &DEFAULT_TARGET_DB);
    }),
    ("all-minimum", |s| set_all(&s.p, 0.0)),
    ("all-maximum", |s| set_all(&s.p, 1.0)),
];

/// Sample data for the README image: a mix that needs a little help, with the assistant on.
fn showcase(s: &mut Offscreen) {
    s.t = Telemetry::default();
    let t = &s.t;
    // Octave-spaced noise rows, louder towards the bass, plus a quieter independent side signal.
    let (mut rows, mut seed) = ([[0.0f32; 11]; 2], 12_345u32);
    for i in 0..32_768usize {
        let [mid, side] = std::array::from_fn(|c| {
            for (k, row) in rows[c].iter_mut().enumerate().filter(|(k, _)| i % (1 << k) == 0) {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *row = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 1.22f32.powi(k as i32);
            }
            rows[c].iter().sum::<f32>()
        });
        t.scope_push_in(0.05 * mid + 0.015 * side, 0.05 * mid - 0.015 * side);
        t.scope_push(0.085 * mid + 0.03 * side, 0.085 * mid - 0.03 * side);
    }
    for i in 0..150 {
        let x = i as f32;
        let dry = -18.6 + 1.1 * (x / 13.0).sin() + 0.5 * (x / 5.0).sin();
        t.hist_push(dry, -14.2 + 0.4 * (dry + 18.6));
    }
    for (field, v) in [
        (&t.st_in, -18.2),
        (&t.st_out, -14.0),
        (&t.loudness, -18.4),
        (&t.crest, 13.1),
        (&t.peak_in, 0.42),
        (&t.peak_out, 0.88),
        (&t.true_peak, 0.89),
        (&t.limiter_gain, 0.81),
        (&t.target_trim_db, 0.4),
        (&t.ai_input, 3.2),
        (&t.ai_low, -1.6),
        (&t.ai_mid, 0.4),
        (&t.ai_high, 2.1),
        (&t.ai_glue, 0.32),
        (&t.ai_width, 1.12),
        (&t.ai_output, 0.6),
        (&t.ai_clip, 0.18),
        (&t.out_integrated, -14.1),
        (&t.mix_progress, 1.0),
    ] {
        field.store(v, Ordering::Relaxed);
    }
    let fitted = [0.6, 0.9, -1.6, -2.2, -0.8, 0.4, 1.0, 1.6, 2.1, 1.4];
    for (k, gain) in fitted.into_iter().enumerate() {
        t.eq_bands[k].store(gain, Ordering::Relaxed);
        t.tone[k].store(DEFAULT_TARGET_DB[k] - gain, Ordering::Relaxed);
    }
    t.mix_codes[0].store((Code::BandExcess as u32) << 8 | 3, Ordering::Relaxed);
    t.mix_values[0].store(4.6, Ordering::Relaxed);
    for (param, value) in [
        (&s.p.low_db, 1.2),
        (&s.p.high_db, 0.8),
        (&s.p.dyn_tone, 0.35),
        (&s.p.glue, 0.2),
        (&s.p.mb_amount, 0.3),
        (&s.p.clip, 0.2),
    ] {
        // SAFETY: `s` owns the parameter for the whole call.
        unsafe { param.as_ptr()._internal_set_normalized_value(param.preview_normalized(value)) };
    }
    s.tracks.truncate(4);
    for (track, lufs) in s.tracks.iter_mut().zip([-21.4, -19.8, -22.3, -20.6]) {
        track.lufs = lufs;
    }
}

fn set_all(p: &NeuralTrackParams, normalized: f32) {
    for (_, ptr, _) in p.param_map() {
        // SAFETY: `p` owns the parameters for the whole call.
        unsafe { ptr._internal_set_normalized_value(normalized) };
    }
}

fn state(name: &str, scale: f32) -> Offscreen {
    let setup = STATES.iter().find(|s| s.0 == name).expect("known state").1;
    let mut s = Offscreen::new(scale, demo_telemetry());
    setup(&mut s);
    s.settle();
    s
}

/// What is wrong with the drawn text: too small, cut off, outside the window or over other text.
fn text_faults(s: &Offscreen, what: &str) -> Vec<String> {
    let window = Rect::from_min_size(Pos2::ZERO, base_size());
    let texts = s.texts();
    assert!(texts.len() > 80, "{what}: only {} strings drawn", texts.len());
    let mut faults = Vec::new();
    for (i, (text, ink, clip, size, elided)) in texts.iter().enumerate() {
        if *size < 10.5 {
            faults.push(format!("{what}: `{text}` is {size} px"));
        }
        if !s.ctx.fonts_mut(|f| f.has_glyphs(&FontId::proportional(LABEL), text.trim_matches('\n'))) {
            faults.push(format!("{what}: `{text}` has a glyph the fonts lack"));
        }
        // Anti-aliasing may touch the next pixel, hence the half point.
        if *elided || !clip.intersect(window).expand(0.5).contains_rect(*ink) {
            faults.push(format!("{what}: `{text}` is cut off at {ink:?}"));
        }
        for (other, o, ..) in &texts[..i] {
            if ink.intersect(*o).is_positive() {
                faults.push(format!("{what}: `{text}` overlaps `{other}`"));
            }
        }
    }
    faults
}

#[test]
fn text_is_readable_in_every_state() {
    let faults: Vec<String> = std::thread::scope(|scope| {
        let runs: Vec<_> = STATES
            .iter()
            .flat_map(|(name, _)| [1.0, 2.0].map(|scale| (name, scale)))
            .map(|(name, scale)| scope.spawn(move || text_faults(&state(name, scale), &format!("{name} @{scale}x"))))
            .collect();
        runs.into_iter().flat_map(|r| r.join().unwrap()).collect()
    });
    assert!(faults.is_empty(), "{} faults:\n{}", faults.len(), faults.join("\n"));
}

#[test]
fn controls_are_big_enough_and_apart() {
    for name in ["playing", "reference-loaded"] {
        let controls = state(name, 1.0).controls();
        assert!(controls.len() > 30, "{name}: only {} controls", controls.len());
        for (i, (id, r)) in controls.iter().enumerate() {
            // Rects come back from sums of f32 offsets, hence the epsilon.
            assert!(r.width() > HIT - 0.1 && r.height() > HIT - 0.1, "{name}: {id:?} at {r:?} is only {:?}", r.size());
            for (_, o) in &controls[..i] {
                assert!(!r.shrink(0.1).intersect(o.shrink(0.1)).is_positive(), "{name}: controls overlap at {r:?} and {o:?}");
            }
        }
    }
}

#[test]
fn hovering_never_breaks_the_text_under_it() {
    let mut s = state("playing", 1.0);
    let before = text_faults(&s, "hover");
    // Low node, analyzer readout and a header pill. No tooltips: they cover text on purpose.
    let node = s.ctx.read_response(egui::Id::unique(("eq-node", 0))).unwrap().rect.center();
    for at in [node, pos2(400.0, 120.0), pos2(1020.0, 28.0)] {
        s.hover(at);
        assert_eq!(text_faults(&s, "hover"), before, "hovering {at:?}");
    }
}

#[test]
fn eq_node_badges_stay_inside_the_analyzer() {
    for name in ["all-minimum", "all-maximum"] {
        for node in 0..3 {
            let mut s = state(name, 1.0);
            let at = s.ctx.read_response(egui::Id::unique(("eq-node", node))).unwrap().rect.center();
            s.hover(at);
            let (text, ink, clip, ..) =
                s.texts().into_iter().find(|t| t.0.contains(" dB  ") && !t.0.contains("PEAK") && !t.0.contains("TONE")).expect("a badge");
            assert!(clip.contains_rect(ink), "{name}: `{text}` at {ink:?} leaves {clip:?}");
        }
    }
}

#[test]
fn a_delivery_preset_button_takes_clicks() {
    let mut s = state("playing", 1.0);
    let (_, ink, ..) = s.texts().into_iter().find(|t| t.0 == "CLUB").expect("the CLUB button");
    s.hover(ink.center());
    for pressed in [true, false] {
        s.frame(vec![Event::PointerButton {
            pos: ink.center(),
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }]);
    }
    let log = s.gui.log.lock().unwrap();
    assert!(log.iter().any(|c| c.0 == "set" && c.1 == s.p.target_lufs.as_ptr()), "CLUB sets the target");
}

/// The host calls made by pressing `key` with the control `pick` finds in focus:
/// `(kind, parameter id, normalized value)`.
fn press(pick: impl Fn(&Offscreen) -> egui::Id, key: egui::Key, modifiers: egui::Modifiers) -> Vec<(&'static str, String, f32)> {
    let mut s = state("playing", 1.0);
    let id = pick(&s);
    s.ctx.memory_mut(|m| m.request_focus(id));
    s.frame(vec![]);
    s.frame(vec![]);
    s.gui.log.lock().unwrap().clear();
    s.frame(vec![Event::ModifiersChanged(modifiers)]);
    for pressed in [true, false] {
        s.frame(vec![Event::Key { key, physical_key: None, pressed, repeat: false, modifiers }]);
    }
    assert!(s.ctx.memory(|m| m.has_focus(id)), "the key must not move the focus");
    assert_eq!(text_faults(&s, "focused"), Vec::<String>::new());
    let params = s.p.param_map();
    let name = |ptr| params.iter().find(|p| p.1 == ptr).expect("a known parameter").0.clone();
    let log = s.gui.log.lock().unwrap();
    log.iter().map(|c| (c.0, name(c.1), c.2)).collect()
}

/// The `nth` control from the left in the row at `y`.
fn in_row(nth: usize, y: std::ops::Range<f32>) -> impl Fn(&Offscreen) -> egui::Id {
    move |s| {
        let mut row: Vec<_> = s.controls().into_iter().filter(|(_, r)| y.contains(&r.center().y)).collect();
        row.sort_by(|a, b| a.1.left().total_cmp(&b.1.left()));
        row[nth].0
    }
}

#[test]
fn keys_step_a_focused_control_as_one_gesture() {
    use egui::{Key, Modifiers};
    let p = NeuralTrackParams::default();
    let (knobs, sliders) = (530.0..560.0, 370.0..395.0);
    // The value set, after checking the call was one gesture on `id`.
    let one_gesture = |log: Vec<(&'static str, String, f32)>, id: &str| {
        assert_eq!(log.iter().map(|c| c.0).collect::<Vec<_>>(), ["begin", "set", "end"], "{log:?}");
        assert!(log.iter().all(|c| c.1 == id), "{log:?}");
        log[1].2
    };

    let low = one_gesture(press(in_row(0, knobs.clone()), Key::ArrowUp, Modifiers::NONE), "low");
    assert!((low - 0.51).abs() < 1e-3, "{low}");

    // CEILING has 0.1 dB steps over 12 dB, more than the usual fine step.
    let ceiling = one_gesture(press(in_row(8, knobs), Key::ArrowDown, Modifiers::SHIFT), "ceiling");
    assert!((p.ceiling_db.preview_plain(ceiling) + 1.1).abs() < 1e-3, "{ceiling}");

    assert!(press(in_row(0, sliders), Key::Enter, Modifiers::NONE).is_empty(), "Enter must not zero a slider");

    // EQ nodes: up and down for gain, left and right for frequency.
    let node = |_: &Offscreen| egui::Id::unique(("eq-node", 1));
    let freq = p.mid_freq.default_normalized_value();
    assert!(one_gesture(press(node, Key::ArrowUp, Modifiers::NONE), "mid") > 0.5);
    assert!(one_gesture(press(node, Key::ArrowDown, Modifiers::NONE), "mid") < 0.5);
    let right = one_gesture(press(node, Key::ArrowRight, Modifiers::NONE), "mid_freq");
    let fine = one_gesture(press(node, Key::ArrowRight, Modifiers::SHIFT), "mid_freq");
    assert!(freq < fine && fine < right, "{freq} {fine} {right}");
    assert!(one_gesture(press(node, Key::ArrowLeft, Modifiers::NONE), "mid_freq") < freq);
}

/// Every state at 1x, and the README image at 2x:
/// `NT_RENDER_DIR=/tmp/ui cargo test --release -p neural_track --lib render_ui -- --ignored`
#[test]
#[ignore = "writes PNGs"]
fn render_ui() {
    let dir = std::path::PathBuf::from(std::env::var("NT_RENDER_DIR").expect("NT_RENDER_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, _) in STATES {
        state(name, 1.0).save(&dir.join(format!("{name}.png")));
    }
    let mut focused = state("showcase", 2.0);
    focused.ctx.memory_mut(|m| m.request_focus(egui::Id::unique(("eq-node", 1))));
    focused.frame(vec![]);
    focused.frame(vec![]);
    focused.save(&dir.join("focused-node.png"));
    state("showcase", 2.0).save(&dir.join("neural-track-ui.png"));
}
