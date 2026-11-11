use crate::meters::{self, Meters};
use crate::spectrum::{self, Spectrum};
use crate::vectorscope::{self, Vectorscope};
use crate::{lerp, NeuralMasterParams, Telemetry, HIST_LEN};
use nih_plug::prelude::*;
use nih_plug_egui::create_egui_editor;
use nih_plug_egui::egui::{
    self, pos2, vec2, Align2, Color32, FontId, Rect, RichText, Sense, Stroke, Ui,
};
use nih_plug_egui::widgets;
use std::sync::atomic::Ordering;
use std::sync::Arc;

// Analyzer look after Flux Pure Analyzer: near-black panes, thin grid, monospace readouts,
// green/yellow/red level meters.
const BG: Color32 = Color32::from_rgb(0x0b, 0x0d, 0x10);
const PANEL: Color32 = Color32::from_rgb(0x15, 0x18, 0x1d);
const TEXT: Color32 = Color32::from_rgb(0xdc, 0xe3, 0xee);
const DIM: Color32 = Color32::from_rgb(0x74, 0x7e, 0x8e);
const ACCENT: Color32 = Color32::from_rgb(0x3c, 0xc8, 0xd8);
const AMBER: Color32 = Color32::from_rgb(0xe6, 0xb0, 0x66);
const EDGE: Color32 = Color32::from_rgb(0x24, 0x29, 0x31);
const SPEC: Color32 = Color32::from_rgb(0x6b, 0x8c, 0xff);
const GREEN: Color32 = Color32::from_rgb(0x3d, 0xd6, 0x8c);
const YELLOW: Color32 = Color32::from_rgb(0xf2, 0xc9, 0x4c);
const RED: Color32 = Color32::from_rgb(0xeb, 0x57, 0x57);

const RAIL_W: f32 = 150.0;
const METER_H: f32 = 240.0;
const MODULE_H: f32 = 124.0;
const HIST_H: f32 = 60.0;
const ANALYZER_H: f32 = 190.0;

fn load(field: &AtomicF32) -> f32 {
    field.load(Ordering::Relaxed)
}

pub(crate) fn create(
    params: Arc<NeuralMasterParams>,
    telemetry: Arc<Telemetry>,
) -> Option<Box<dyn Editor>> {
    create_egui_editor(
        params.editor_state.clone(),
        (Spectrum::new(), Vectorscope::new(), Meters::new()),
        |ctx, _| style(ctx),
        move |ctx, setter, (spectrum, scope, meters)| {
            let dt = ctx.input(|i| i.stable_dt);
            spectrum.update(&telemetry, dt);
            scope.update(&telemetry, dt);
            meters.step(
                amp_db(load(&telemetry.peak_in)),
                amp_db(load(&telemetry.peak_out)),
                20.0 * load(&telemetry.limiter_gain).max(1e-6).log10(),
                dt,
            );
            frame(ctx, &params, &telemetry, setter, spectrum, scope, meters);
        },
    )
}

fn style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG;
    visuals.override_text_color = Some(TEXT);
    visuals.widgets.noninteractive.bg_fill = PANEL;
    visuals.widgets.noninteractive.bg_stroke.color = EDGE;
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.35);
    ctx.set_visuals(visuals);
}

/// One GUI frame. Returns the rect the content occupies, so a test can check it fits the window.
fn frame(
    ctx: &egui::Context,
    p: &NeuralMasterParams,
    t: &Telemetry,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    scope: &Vectorscope,
    meters: &Meters,
) -> Rect {
    egui::CentralPanel::default()
        .frame(egui::Frame::default().fill(BG).inner_margin(12.0))
        .show(ctx, |ui| {
            draw(ui, p, t, setter, spec, scope, meters);
            // The panel stretches min_rect over the whole window, so the cursor is the real bottom.
            Rect::from_min_max(
                ui.min_rect().min,
                pos2(ui.min_rect().right(), ui.cursor().top()),
            )
        })
        .inner
}

fn small(text: impl Into<String>, color: Color32) -> RichText {
    RichText::new(text).size(10.0).color(color)
}

fn panel<R>(ui: &mut Ui, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    panel_with(
        ui,
        |ui| {
            ui.label(small(title, DIM));
        },
        add,
    )
}

fn panel_with<R>(ui: &mut Ui, head: impl FnOnce(&mut Ui), add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::default()
        .fill(PANEL)
        .stroke(Stroke::new(1.0_f32, EDGE))
        .corner_radius(2.0_f32)
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            head(ui);
            ui.add_space(4.0);
            add(ui)
        })
        .inner
}

/// A module card: title with a one-line hover explanation and its bypass button.
fn module<R>(
    ui: &mut Ui,
    title: &str,
    tip: &str,
    bypass: &BoolParam,
    setter: &ParamSetter<'_>,
    add: impl FnOnce(&mut Ui) -> R,
) -> R {
    let head = |ui: &mut Ui| {
        ui.horizontal(|ui| {
            ui.label(small(title, DIM)).on_hover_text(tip);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                pill(ui, "BYPASS", bypass, setter);
            });
        });
    };
    panel_with(ui, head, add)
}

/// Filled area between `points` and a horizontal baseline, shaded from `base` at the baseline to
/// `color` at `full` px above it. The shade depends on height only, so neighbouring triangles
/// agree and steep slopes do not stripe. A polygon would have to be convex,
/// so this is a triangle strip.
fn fill_between(
    points: &[egui::Pos2],
    base_y: f32,
    color: Color32,
    base: Color32,
    full: f32,
) -> egui::Shape {
    let mut mesh = egui::Mesh::default();
    for pt in points {
        let shade = ((base_y - pt.y).abs() / full).clamp(0.0, 1.0);
        mesh.colored_vertex(pos2(pt.x, base_y), base);
        mesh.colored_vertex(*pt, base.lerp_to_gamma(color, shade));
    }
    for i in 0..points.len() as u32 - 1 {
        let a = 2 * i;
        mesh.add_triangle(a, a + 1, a + 2);
        mesh.add_triangle(a + 1, a + 3, a + 2);
    }
    egui::Shape::mesh(mesh)
}

/// A label over a monospace readout.
fn metric(ui: &mut Ui, label: &str, value: String, color: Color32) {
    ui.label(small(label, DIM));
    ui.label(RichText::new(value).monospace().size(13.0).color(color));
}

fn pill(ui: &mut Ui, label: &str, param: &BoolParam, setter: &ParamSetter<'_>) {
    let value = param.value();
    if ui.selectable_label(value, label).clicked() {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, !value);
        setter.end_set_parameter(param);
    }
}

fn slider(ui: &mut Ui, label: &str, param: &FloatParam, setter: &ParamSetter<'_>) {
    ui.label(small(label, DIM));
    ui.add(widgets::ParamSlider::for_param(param, setter).with_width(84.0));
}

fn db_string(v: f32) -> String {
    if v >= 0.0 {
        format!("+{v:.1} dB")
    } else {
        format!("{v:.1} dB")
    }
}

fn amp_db(amplitude: f32) -> f32 {
    if amplitude > 1e-7 {
        20.0 * amplitude.log10()
    } else {
        -140.0
    }
}

/// Magnitude of the chain's parallel band split (200 Hz / 4 kHz one-poles) at `f`.
/// Analog prototype of the digital one-poles: display only, slightly off near Nyquist.
fn eq_db(f: f32, low_db: f32, mid_db: f32, high_db: f32) -> f32 {
    let gain = |db: f32| 10f32.powf(db / 20.0);
    let (gl, gm, gh) = (gain(low_db), gain(mid_db), gain(high_db));
    let pole = |fc: f32| {
        let x = f / fc;
        let d = 1.0 + x * x;
        (1.0 / d, -x / d)
    };
    let (ar, ai) = pole(200.0);
    let (br, bi) = pole(4000.0);
    // low*a + mid*(b - a) + high*(1 - b)
    let re = gh + (gm - gh) * br + (gl - gm) * ar;
    let im = (gm - gh) * bi + (gl - gm) * ai;
    10.0 * (re * re + im * im).max(1e-12).log10()
}

fn eq_display(
    ui: &mut Ui,
    p: &NeuralMasterParams,
    t: &Telemetry,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
) {
    const DB_RANGE: f32 = 15.0;
    const POINTS: usize = 96;
    // Fixed dBFS window for the spectrum; its own scale, unrelated to the EQ dB axis.
    const SPEC_FLOOR_DB: f32 = -90.0;
    const SPEC_CEIL_DB: f32 = -10.0;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), ANALYZER_H), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0_f32, BG);
    painter.rect_stroke(rect, 2.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);

    let x = |f: f32| rect.left() + (f / 20.0).ln() / 1000f32.ln() * rect.width();
    let y = |db: f32| rect.center().y - db / DB_RANGE * rect.height() * 0.5;
    let font = FontId::proportional(10.0);

    // Output spectrum, behind everything else.
    let sy = |db: f32| {
        let frac = (db - SPEC_FLOOR_DB) / (SPEC_CEIL_DB - SPEC_FLOOR_DB);
        rect.bottom() - frac.clamp(0.0, 1.0) * rect.height()
    };
    let trace = |db: &[f32; spectrum::POINTS]| -> Vec<egui::Pos2> {
        (0..spectrum::POINTS)
            .map(|i| pos2(x(spectrum::freq(i)), sy(db[i])))
            .collect()
    };
    let spec_pts = trace(&spec.db);
    painter.add(fill_between(
        &spec_pts,
        rect.bottom(),
        SPEC.gamma_multiply(0.6),
        SPEC.gamma_multiply(0.03),
        rect.height(),
    ));
    // A wide faint stroke under the trace reads as glow.
    painter.add(egui::Shape::line(
        spec_pts.clone(),
        Stroke::new(4.0_f32, SPEC.gamma_multiply(0.18)),
    ));
    painter.add(egui::Shape::line(spec_pts, Stroke::new(1.5_f32, SPEC)));
    painter.add(egui::Shape::line(
        trace(&spec.peak),
        Stroke::new(1.0_f32, TEXT.gamma_multiply(0.45)),
    ));
    for db in [-40.0, -60.0, -80.0_f32] {
        painter.text(
            pos2(rect.left() + 4.0, sy(db) - 1.0),
            Align2::LEFT_BOTTOM,
            format!("{db:.0}"),
            FontId::monospace(9.0),
            SPEC.gamma_multiply(0.7),
        );
    }

    // Tonal balance: measured band energy behind the curve.
    let bands = [
        ("LOW", &t.low, 20.0, 200.0),
        ("MID", &t.mid, 200.0, 4000.0),
        ("HIGH", &t.high, 4000.0, 20_000.0),
    ];
    for (name, field, f0, f1) in bands {
        let v = load(field).clamp(0.0, 1.0);
        let top = rect.bottom() - v * rect.height() * 0.3;
        let bar = Rect::from_min_max(pos2(x(f0) + 1.0, top), pos2(x(f1) - 1.0, rect.bottom()));
        painter.rect_filled(bar, 0.0_f32, ACCENT.gamma_multiply(0.07));
        painter.text(
            pos2(bar.center().x, rect.bottom() - 4.0),
            Align2::CENTER_BOTTOM,
            format!("{name} {:.0}%", v * 100.0),
            font.clone(),
            DIM,
        );
    }

    // Log grid: every 1-2-3..9 step, decades stronger.
    for decade in [10.0, 100.0, 1000.0, 10_000.0_f32] {
        for m in 1..10 {
            let f = decade * m as f32;
            if f > 20.0 && f < 20_000.0 {
                let color = if m == 1 { EDGE } else { EDGE.gamma_multiply(0.45) };
                painter.line_segment(
                    [pos2(x(f), rect.top()), pos2(x(f), rect.bottom())],
                    Stroke::new(1.0_f32, color),
                );
            }
        }
    }
    for (f, label) in [(50.0, "50"), (100.0, "100"), (200.0, "200"), (500.0, "500"), (1000.0, "1k"), (2000.0, "2k"), (5000.0, "5k"), (10_000.0, "10k")] {
        painter.text(
            pos2(x(f) + 3.0, rect.top() + 3.0),
            Align2::LEFT_TOP,
            label,
            font.clone(),
            DIM,
        );
    }
    for db in [-12.0, -6.0, 0.0, 6.0, 12.0_f32] {
        let color = if db == 0.0 { DIM } else { EDGE };
        painter.line_segment(
            [pos2(rect.left(), y(db)), pos2(rect.right(), y(db))],
            Stroke::new(1.0_f32, color),
        );
        painter.text(
            pos2(rect.right() - 4.0, y(db) - 1.0),
            Align2::RIGHT_BOTTOM,
            format!("{db:+.0}"),
            font.clone(),
            ACCENT.gamma_multiply(0.7),
        );
    }

    let manual = [p.low_db.value(), p.mid_db.value(), p.high_db.value()];
    let ai = [load(&t.ai_low), load(&t.ai_mid), load(&t.ai_high)];
    let strength = if p.ai_assist.value() {
        p.ai_strength.value()
    } else {
        0.0
    };
    // Same per-band dB crossfade the audio thread applies.
    let applied = [0, 1, 2].map(|i| lerp(manual[i], ai[i], strength));
    let curve = |g: [f32; 3]| -> Vec<egui::Pos2> {
        (0..POINTS)
            .map(|i| {
                let f = 20.0 * 1000f32.powf(i as f32 / (POINTS - 1) as f32);
                pos2(
                    x(f),
                    y(eq_db(f, g[0], g[1], g[2]).clamp(-DB_RANGE, DB_RANGE)),
                )
            })
            .collect()
    };

    let applied_pts = curve(applied);
    let eq_fill = ACCENT.gamma_multiply(0.18);
    painter.add(fill_between(&applied_pts, y(0.0), eq_fill, eq_fill, 1.0));
    if strength > 0.0 {
        painter.extend(egui::Shape::dashed_line(
            &curve(ai),
            Stroke::new(1.0_f32, AMBER),
            5.0,
            4.0,
        ));
    }
    painter.add(egui::Shape::line(applied_pts, Stroke::new(2.0_f32, ACCENT)));

    // Draggable nodes, one per band, at the band's manual gain.
    let nodes = [(&p.low_db, 60.0), (&p.mid_db, 900.0), (&p.high_db, 8_000.0)];
    for (i, (param, f)) in nodes.into_iter().enumerate() {
        let center = pos2(x(f), y(param.value().clamp(-DB_RANGE, DB_RANGE)));
        let resp = ui
            .interact(
                Rect::from_center_size(center, vec2(20.0, 20.0)),
                egui::Id::new(("eq-node", i)),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(egui::CursorIcon::ResizeVertical);
        if resp.drag_started() || resp.double_clicked() {
            setter.begin_set_parameter(param);
        }
        if let (true, Some(pos)) = (resp.dragged(), resp.interact_pointer_pos()) {
            setter.set_parameter(
                param,
                (rect.center().y - pos.y) / (rect.height() * 0.5) * DB_RANGE,
            );
        }
        if resp.double_clicked() {
            setter.set_parameter(param, param.default_plain_value());
        }
        if resp.drag_stopped() || resp.double_clicked() {
            setter.end_set_parameter(param);
        }
        let active = resp.hovered() || resp.dragged();
        painter.circle(
            center,
            if active { 6.5 } else { 5.0 },
            PANEL,
            Stroke::new(2.0_f32, if active { TEXT } else { ACCENT }),
        );
    }
    let legend = painter.text(
        pos2(rect.left() + 30.0, rect.top() + 16.0),
        Align2::LEFT_TOP,
        "APPLIED EQ",
        font.clone(),
        ACCENT,
    );
    painter.text(
        pos2(legend.right() + 12.0, legend.top()),
        Align2::LEFT_TOP,
        "AI SUGGESTION (DASHED)",
        font,
        AMBER,
    );
    let delta = |f: f32| eq_db(f, ai[0], ai[1], ai[2]) - eq_db(f, manual[0], manual[1], manual[2]);
    ui.label(small(
        format!(
            "AI - MANUAL  100 Hz {:+.1}   1 kHz {:+.1}   10 kHz {:+.1} dB    SPECTRUM dBFS (LEFT), EQ dB (RIGHT)",
            delta(100.0),
            delta(1000.0),
            delta(10_000.0)
        ),
        DIM,
    ));
}

/// Copies the AI settings into manual and zeroes strength. The sound jumps from the current
/// blend to the full suggestion, since AI strength is no longer mixed in.
fn apply_ai(p: &NeuralMasterParams, t: &Telemetry, setter: &ParamSetter<'_>) {
    let set = |param: &FloatParam, value: f32| {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, value);
        setter.end_set_parameter(param);
    };
    set(&p.input_db, load(&t.ai_input));
    set(&p.low_db, load(&t.ai_low));
    set(&p.mid_db, load(&t.ai_mid));
    set(&p.high_db, load(&t.ai_high));
    set(&p.glue, load(&t.ai_glue));
    set(&p.width, load(&t.ai_width));
    set(&p.output_db, load(&t.ai_output));
    set(&p.ai_strength, 0.0);
}

/// Meter colour at a level: green, blending to yellow from -12 dBFS and to red from -3 dBFS.
fn level_color(db: f32) -> Color32 {
    if db < -3.0 {
        GREEN.lerp_to_gamma(YELLOW, ((db + 12.0) / 9.0).clamp(0.0, 1.0))
    } else {
        YELLOW.lerp_to_gamma(RED, ((db + 3.0) / 3.0).clamp(0.0, 1.0))
    }
}

/// Label, a 16 px bar drawn by `paint` (with room for a scale on its right) and a readout.
fn meter_column(
    ui: &mut Ui,
    label: &str,
    value: String,
    value_color: Color32,
    paint: impl FnOnce(&egui::Painter, Rect),
) {
    ui.vertical(|ui| {
        ui.set_width(36.0);
        ui.label(small(label, DIM));
        let (rect, _) = ui.allocate_exact_size(vec2(36.0, METER_H), Sense::hover());
        let bar = Rect::from_min_size(rect.min, vec2(16.0, METER_H));
        let painter = ui.painter_at(rect);
        painter.rect_filled(bar.expand(1.0), 1.0_f32, BG);
        paint(&painter, bar);
        ui.label(RichText::new(value).monospace().size(10.0).color(value_color));
    });
}

fn scale_mark(painter: &egui::Painter, bar: Rect, y: f32, text: String) {
    painter.text(
        pos2(bar.right() + 4.0, y),
        Align2::LEFT_CENTER,
        text,
        FontId::monospace(8.0),
        DIM,
    );
}

/// Vertical colour-graded strip from `from_db` up to `to_db` on the 60 dB scale.
fn level_strip(bar: Rect, y: impl Fn(f32) -> f32, to_db: f32, alpha: f32) -> egui::Shape {
    let mut mesh = egui::Mesh::default();
    let stops = [-60.0, -12.0, -7.5, -3.0, -1.5, 0.0_f32];
    let top = to_db.clamp(-60.0, 0.0);
    for db in stops.into_iter().filter(|d| *d < top).chain([top]) {
        let color = level_color(db).gamma_multiply(alpha);
        mesh.colored_vertex(pos2(bar.left(), y(db)), color);
        mesh.colored_vertex(pos2(bar.right(), y(db)), color);
    }
    for i in 0..(mesh.vertices.len() as u32 / 2).saturating_sub(1) {
        let a = 2 * i;
        mesh.add_triangle(a, a + 1, a + 2);
        mesh.add_triangle(a + 1, a + 3, a + 2);
    }
    egui::Shape::mesh(mesh)
}

/// Peak level on a 60 dB scale: a continuous colour-graded bar over a faint copy of the full
/// scale, and a peak-hold marker whose value is the readout.
fn level_meter(ui: &mut Ui, label: &str, db: f32, hold: f32) {
    let value = if hold > meters::FLOOR_DB {
        format!("{hold:.1}")
    } else {
        "--".to_string()
    };
    let value_color = if hold > -0.5 { RED } else { TEXT };
    meter_column(ui, label, value, value_color, |painter, bar| {
        let y = |db: f32| bar.bottom() - bar.height() * ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        painter.add(level_strip(bar, y, 0.0, 0.12));
        painter.add(level_strip(bar, y, db, 1.0));
        if hold > meters::FLOOR_DB {
            painter.line_segment(
                [pos2(bar.left(), y(hold)), pos2(bar.right(), y(hold))],
                Stroke::new(2.0_f32, level_color(hold)),
            );
        }
        for mark in [-6.0, -12.0, -24.0, -36.0, -48.0_f32] {
            scale_mark(painter, bar, y(mark), format!("{:.0}", -mark));
        }
    });
}

/// Limiter gain reduction, 0..12 dB from the top.
fn gr_meter(ui: &mut Ui, gr_db: f32) {
    meter_column(ui, "GR", format!("{gr_db:.1}"), TEXT, |painter, bar| {
        let y = |d: f32| bar.top() + bar.height() * (d / 12.0).clamp(0.0, 1.0);
        painter.rect_filled(bar, 0.0_f32, AMBER.gamma_multiply(0.10));
        let lit = Rect::from_x_y_ranges(bar.x_range(), bar.top()..=y(-gr_db));
        painter.rect_filled(lit, 0.0_f32, AMBER);
        for mark in [3.0, 6.0, 9.0_f32] {
            scale_mark(painter, bar, y(mark), format!("{mark:.0}"));
        }
    });
}

/// Short-term loudness of the dry input and of the processed signal, newest on the right.
fn history_graph(ui: &mut Ui, p: &NeuralMasterParams, t: &Telemetry) {
    const TOP_LUFS: f32 = -6.0;
    const BOTTOM_LUFS: f32 = -36.0;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), HIST_H), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0_f32, BG);
    let y = |lufs: f32| {
        let frac = (TOP_LUFS - lufs.clamp(BOTTOM_LUFS, TOP_LUFS)) / (TOP_LUFS - BOTTOM_LUFS);
        rect.top() + frac * rect.height()
    };
    let x = |i: usize| rect.left() + i as f32 / (HIST_LEN - 1) as f32 * rect.width();
    let font = FontId::proportional(10.0);
    for lufs in [-12.0, -18.0, -24.0, -30.0_f32] {
        painter.line_segment(
            [pos2(rect.left(), y(lufs)), pos2(rect.right(), y(lufs))],
            Stroke::new(1.0_f32, EDGE),
        );
        if lufs % 12.0 == 0.0 {
            painter.text(
                pos2(rect.left() + 3.0, y(lufs) - 1.0),
                Align2::LEFT_BOTTOM,
                format!("{lufs:.0}"),
                font.clone(),
                DIM,
            );
        }
    }
    let target = y(p.target_lufs.value());
    painter.extend(egui::Shape::dashed_line(
        &[pos2(rect.left(), target), pos2(rect.right(), target)],
        Stroke::new(1.0_f32, AMBER),
        5.0,
        4.0,
    ));
    let (dry, wet) = t.hist_read();
    for (series, color) in [(dry, DIM), (wet, ACCENT)] {
        // Silence and the not-yet-recorded start break the line instead of hugging the floor.
        let mut run: Vec<egui::Pos2> = Vec::new();
        for (i, v) in series.into_iter().chain([-70.0]).enumerate() {
            if v > -60.0 {
                run.push(pos2(x(i), y(v)));
            } else {
                if run.len() > 1 {
                    painter.add(egui::Shape::line(
                        std::mem::take(&mut run),
                        Stroke::new(1.5_f32, color),
                    ));
                }
                run.clear();
            }
        }
    }
    let mut right = rect.right() - 6.0;
    for (text, color) in [
        ("TARGET", AMBER),
        ("OUT, BEFORE MATCH", ACCENT),
        ("IN", DIM),
    ] {
        let label = painter.text(
            pos2(right, rect.top() + 3.0),
            Align2::RIGHT_TOP,
            text,
            font.clone(),
            color,
        );
        right = label.left() - 10.0;
    }
}

fn rail(ui: &mut Ui, p: &NeuralMasterParams, t: &Telemetry, m: &Meters) {
    let tp_db = amp_db(load(&t.true_peak));
    let over = tp_db > p.ceiling_db.value() + 0.1;

    panel(ui, "I/O", |ui| {
        ui.set_width(RAIL_W - 22.0);
        ui.horizontal_top(|ui| {
            level_meter(ui, "IN", m.level[0], m.hold[0]);
            level_meter(ui, "OUT", m.level[1], m.hold[1]);
            gr_meter(ui, m.gr);
        });
        ui.add_space(6.0);
        metric(
            ui,
            "LOUDNESS",
            format!("{:.1} LUFS*", load(&t.loudness)),
            TEXT,
        );
        let unreachable = load(&t.target_unreachable) > 0.5;
        metric(
            ui,
            &if unreachable {
                "TARGET: OUT OF REACH".to_string()
            } else {
                format!("TARGET  LEVEL {:+.1} dB", load(&t.target_trim_db))
            },
            format!("{:.1} LUFS*", p.target_lufs.unmodulated_plain_value()),
            if unreachable { AMBER } else { ACCENT },
        );
        let lufs = |v: f32| {
            if v > -60.0 {
                format!("{v:.1}")
            } else {
                "--".to_string()
            }
        };
        metric(
            ui,
            "SHORT-TERM IN / OUT\u{2020}",
            format!("{} / {}", lufs(load(&t.st_in)), lufs(load(&t.st_out))),
            TEXT,
        );
        let (trim_dry, trim_wet) = (load(&t.trim_dry_db), load(&t.trim_wet_db));
        let (matched, matched_color) = if !p.gain_match.value() {
            ("OFF".to_string(), DIM)
        } else if trim_wet < -0.05 {
            (format!("PROC {trim_wet:.1} dB"), ACCENT)
        } else if trim_dry < -0.05 {
            (format!("BYPASS {trim_dry:.1} dB"), ACCENT)
        } else {
            ("0.0 dB".to_string(), ACCENT)
        };
        metric(ui, "GAIN MATCH", matched, matched_color);
        metric(
            ui,
            "TRUE PEAK**",
            format!("{tp_db:.1} dBTP"),
            if over { RED } else { TEXT },
        );
        metric(ui, "CREST", format!("{:.1} dB", load(&t.crest)), TEXT);
    });
}

/// Goniometer of the output with its phase-correlation bar, the same height as the analyzer.
fn vectorscope_display(ui: &mut Ui, scope: &Vectorscope) {
    let (rect, _) = ui.allocate_exact_size(vec2(ANALYZER_H, ANALYZER_H), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0_f32, BG);
    painter.rect_stroke(rect, 2.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);
    let font = FontId::monospace(9.0);

    // Upper half-disc plus the lower half for out-of-phase content: centre above the bar.
    let bar_h = 30.0;
    let plot = Rect::from_min_max(rect.min, pos2(rect.right(), rect.bottom() - bar_h));
    let radius = plot.width().min(plot.height()) * 0.5 - 16.0;
    let c = plot.center();
    let at = |x: f32, y: f32| pos2(c.x + x * radius, c.y - y * radius);
    let grid = Stroke::new(1.0_f32, EDGE);
    painter.circle_stroke(c, radius, grid);
    painter.circle_stroke(c, radius * 0.5, grid);
    let d = std::f32::consts::FRAC_1_SQRT_2;
    for (x, y) in [(0.0, 1.0), (1.0, 0.0), (d, d), (-d, d)] {
        painter.line_segment([at(-x, -y), at(x, y)], grid);
    }
    for (x, y, label) in [(0.0, 1.0, "M"), (-d, d, "L"), (d, d, "R"), (-1.0, 0.0, "+S"), (1.0, 0.0, "-S")] {
        painter.text(at(x * 1.08, y * 1.08), Align2::CENTER_CENTER, label, font.clone(), DIM);
    }

    // Dots with a soft halo, fading with age: the 43 ms window overlaps from frame to frame, so
    // the trace glows out instead of blinking. shortcut: no persistence texture; add one if a
    // longer afterglow is wanted.
    let mut mesh = egui::Mesh::default();
    let n = scope.l.len();
    for (i, (&l, &r)) in scope.l.iter().zip(&scope.r).enumerate() {
        let (x, y) = vectorscope::point(l, r);
        let p = at((x * scope.gain).clamp(-1.0, 1.0), (y * scope.gain).clamp(-1.0, 1.0));
        let age = i as f32 / n as f32;
        let alpha = 0.04 + 0.7 * age * age;
        mesh.add_colored_rect(Rect::from_center_size(p, vec2(4.0, 4.0)), GREEN.gamma_multiply(alpha * 0.2));
        mesh.add_colored_rect(Rect::from_center_size(p, vec2(1.5, 1.5)), GREEN.gamma_multiply(alpha));
    }
    painter.add(egui::Shape::mesh(mesh));
    painter.text(
        pos2(rect.left() + 5.0, rect.top() + 4.0),
        Align2::LEFT_TOP,
        "VECTORSCOPE",
        FontId::proportional(10.0),
        DIM,
    );
    painter.text(
        pos2(rect.right() - 5.0, rect.top() + 4.0),
        Align2::RIGHT_TOP,
        format!("AGC {:+.0} dB", 20.0 * scope.gain.log10()),
        font.clone(),
        DIM,
    );

    // Correlation: -1 (out of phase) .. +1 (mono).
    let corr = scope.correlation.clamp(-1.0, 1.0);
    let track = Rect::from_min_max(
        pos2(rect.left() + 22.0, rect.bottom() - 24.0),
        pos2(rect.right() - 22.0, rect.bottom() - 18.0),
    );
    painter.rect_filled(track, 1.0_f32, PANEL);
    let cx = track.center().x;
    let x = cx + corr * track.width() * 0.5;
    let color = if corr < 0.0 { RED } else if corr < 0.3 { YELLOW } else { GREEN };
    painter.rect_filled(Rect::from_x_y_ranges(cx.min(x)..=cx.max(x), track.y_range()), 0.0_f32, color);
    painter.line_segment([pos2(cx, track.top() - 2.0), pos2(cx, track.bottom() + 2.0)], Stroke::new(1.0_f32, DIM));
    painter.text(pos2(track.left() - 4.0, track.center().y), Align2::RIGHT_CENTER, "-1", font.clone(), DIM);
    painter.text(pos2(track.right() + 4.0, track.center().y), Align2::LEFT_CENTER, "+1", font.clone(), DIM);
    painter.text(
        pos2(cx, rect.bottom() - 2.0),
        Align2::CENTER_BOTTOM,
        format!("CORRELATION {corr:+.2}"),
        font,
        color,
    );
}

fn draw(
    ui: &mut Ui,
    p: &NeuralMasterParams,
    t: &Telemetry,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    scope: &Vectorscope,
    meters: &Meters,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("NEURAL MASTER").size(18.0).strong());
        ui.label(small("EQ  >  DYNAMICS  >  IMAGER  >  MAXIMIZER", DIM));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            pill(ui, "BYPASS", &p.bypass, setter);
            pill(ui, "ASSISTANT", &p.ai_assist, setter);
            pill(ui, "GAIN MATCH", &p.gain_match, setter);
            ui.label(small("ON-DEVICE MLP 11-24-24-7 / NO CLOUD", DIM));
        });
    });
    ui.add_space(6.0);

    ui.horizontal_top(|ui| {
        let main_w = ui.available_width() - RAIL_W - ui.spacing().item_spacing.x;
        ui.vertical(|ui| {
            ui.set_width(main_w);
            ui.horizontal_top(|ui| {
                let eq_w = ui.available_width() - ANALYZER_H - ui.spacing().item_spacing.x;
                ui.vertical(|ui| {
                    ui.set_width(eq_w);
                    eq_display(ui, p, t, setter, spec);
                });
                vectorscope_display(ui, scope);
            });
            ui.add_space(2.0);

            panel(ui, "MASTER ASSISTANT (REFRESHED EVERY 200 ms)", |ui| {
                ui.horizontal(|ui| {
                    ui.label(small("STRENGTH", DIM));
                    ui.add(
                        widgets::ParamSlider::for_param(&p.ai_strength, setter).with_width(100.0),
                    );
                    ui.add_space(12.0);
                    ui.label(small("TARGET", DIM));
                    ui.add(
                        widgets::ParamSlider::for_param(&p.target_lufs, setter).with_width(100.0),
                    );
                    ui.add_space(12.0);
                    if ui
                        .add_enabled(p.ai_assist.value(), egui::Button::new("APPLY AI"))
                        .clicked()
                    {
                        apply_ai(p, t, setter);
                    }
                    ui.add_space(12.0);
                    pill(ui, "HOLD", &p.ai_hold, setter);
                    let progress = load(&t.learn_progress);
                    let status = if progress < 0.0 {
                        "FOLLOWING".to_string()
                    } else if progress < 1.0 {
                        format!("LEARNING {:.0}%", progress * 100.0)
                    } else {
                        "HELD".to_string()
                    };
                    ui.label(small(status, DIM)).on_hover_text(
                        "HOLD listens to 10 s of non-silent audio, sets the suggestion once and keeps it. \
                         Off: the suggestion follows the music every 200 ms.",
                    );
                });
                ui.label(
                    RichText::new(format!(
                        "IN {}   LOW {}   MID {}   HIGH {}   GLUE {:.0}%   WIDTH {:.2}x   OUT {}",
                        db_string(load(&t.ai_input)),
                        db_string(load(&t.ai_low)),
                        db_string(load(&t.ai_mid)),
                        db_string(load(&t.ai_high)),
                        load(&t.ai_glue) * 100.0,
                        load(&t.ai_width),
                        db_string(load(&t.ai_output)),
                    ))
                    .monospace()
                    .size(11.0)
                    .color(if p.ai_assist.value() { AMBER } else { DIM }),
                );
            });
            ui.add_space(2.0);

            ui.columns(4, |cols| {
                module(
                    &mut cols[0],
                    "EQUALIZER",
                    "Three bands split at 200 Hz and 4 kHz. Drag the nodes on the curve or use the sliders.",
                    &p.bypass_eq,
                    setter,
                    |ui| {
                    ui.set_min_height(MODULE_H);
                    slider(ui, "LOW", &p.low_db, setter);
                    slider(ui, "MID", &p.mid_db, setter);
                    slider(ui, "HIGH", &p.high_db, setter);
                    },
                );
                module(
                    &mut cols[1],
                    "DYNAMICS",
                    "Input gain into the glue compressor.",
                    &p.bypass_dyn,
                    setter,
                    |ui| {
                    ui.set_min_height(MODULE_H);
                    slider(ui, "INPUT", &p.input_db, setter);
                    slider(ui, "GLUE", &p.glue, setter);
                    },
                );
                module(
                    &mut cols[2],
                    "IMAGER",
                    "Stereo width: 0 is mono, 1 leaves the image alone, 2 doubles the side signal. \
                     The vectorscope shows the result.",
                    &p.bypass_img,
                    setter,
                    |ui| {
                    ui.set_min_height(MODULE_H);
                    slider(ui, "WIDTH", &p.width, setter);
                    },
                );
                module(
                    &mut cols[3],
                    "MAXIMIZER",
                    "True-peak limiter ceiling and output gain.",
                    &p.bypass_max,
                    setter,
                    |ui| {
                    ui.set_min_height(MODULE_H);
                    slider(ui, "CEILING", &p.ceiling_db, setter);
                    slider(ui, "OUTPUT", &p.output_db, setter);
                    },
                );
            });
            ui.add_space(2.0);

            panel(ui, "SHORT-TERM LOUDNESS, LAST 30 s\u{2020}", |ui| {
                history_graph(ui, p, t)
            });
        });
        ui.vertical(|ui| rail(ui, p, t, meters));
    });

    ui.add_space(4.0);
    ui.label(small(
        "* BS.1770-style K-weighted gated loudness (RBJ coefficients); not a certified R128 meter.",
        DIM,
    ));
    ui.label(small(
        "** 4x Lanczos-interpolated peak estimate, not a certified ITU true-peak meter. The 2 ms limiter lookahead is reported to the host.",
        DIM,
    ));
    ui.label(small(
        "\u{2020} Ungated K-weighted average over about 3 s. Gain match attenuates whichever of bypass and processed is louder and never boosts, so bypass is not a pure wire while it is on.",
        DIM,
    ));
    ui.label(small(
        "AI settings are crossfaded with the manual controls by strength; the ceiling stays yours. Weights are distilled from a synthetic reference teacher, not human-mastered audio.",
        DIM,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use nih_plug::wrapper::state::PluginState;
    use std::f32::consts::TAU;

    /// Records the host calls the editor makes: `(kind, param, normalized value)`.
    #[derive(Default)]
    struct StubGui {
        log: std::sync::Mutex<Vec<(&'static str, ParamPtr, f32)>>,
    }
    impl GuiContext for StubGui {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Standalone
        }
        fn request_resize(&self) -> bool {
            false
        }
        unsafe fn raw_begin_set_parameter(&self, param: ParamPtr) {
            self.log.lock().unwrap().push(("begin", param, 0.0));
        }
        unsafe fn raw_set_parameter_normalized(&self, param: ParamPtr, value: f32) {
            self.log.lock().unwrap().push(("set", param, value));
        }
        unsafe fn raw_end_set_parameter(&self, param: ParamPtr) {
            self.log.lock().unwrap().push(("end", param, 0.0));
        }
        fn get_state(&self) -> PluginState {
            unimplemented!()
        }
        fn set_state(&self, _: PluginState) {
            unimplemented!()
        }
    }

    /// A plausible mid-session look. The real values need audio.
    fn demo_telemetry() -> Telemetry {
        let t = Telemetry::default();
        let (mut rows, mut seed) = ([0.0f32; 8], 12_345u32);
        for i in 0..4096usize {
            // Voss-McCartney pink noise: row k refreshes every 2^k samples.
            for (k, row) in rows.iter_mut().enumerate() {
                if i % (1 << k) == 0 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *row = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                }
            }
            let bass = 0.18 * (TAU * 55.0 * i as f32 / 48_000.0).sin();
            let air = 0.05 * (TAU * 3_100.0 * i as f32 / 48_000.0).sin();
            let mid = rows.iter().sum::<f32>() * 0.06 + bass;
            // Mostly mono with some side content, like a typical master.
            t.scope_push(mid + air + rows[0] * 0.03, mid - air - rows[0] * 0.03);
        }
        for i in 0..150 {
            let dry = -19.0 + 2.5 * (i as f32 / 11.0).sin();
            t.hist_push(dry, dry + 4.5 - (i as f32 / 40.0).min(1.5));
        }
        for (field, v) in [
            (&t.st_in, -18.2),
            (&t.st_out, -14.6),
            (&t.trim_wet_db, -3.6),
            (&t.loudness, -17.8),
            (&t.crest, 12.0),
            (&t.correlation, 0.6),
            (&t.peak_in, 0.5),
            (&t.peak_out, 0.8),
            (&t.true_peak, 0.85),
            (&t.limiter_gain, 0.8),
            (&t.ai_input, 3.2),
            (&t.ai_low, -1.5),
            (&t.ai_mid, 0.8),
            (&t.ai_high, 2.0),
            (&t.ai_glue, 0.4),
            (&t.ai_width, 1.1),
            (&t.ai_output, -0.5),
            (&t.ai_active, 1.0),
        ] {
            field.store(v, Ordering::Relaxed);
        }
        t
    }

    /// Runs the real frame code (twice: the first pass only lays out) and returns its content rect.
    fn content_rect(p: &NeuralMasterParams, t: &Telemetry, spec: &Spectrum, scope: &Vectorscope) -> Rect {
        let (w, h) = p.editor_state.size();
        let ctx = egui::Context::default();
        style(&ctx);
        let gui = StubGui::default();
        let setter = ParamSetter::new(&gui);
        let mut content = Rect::NOTHING;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(w as f32, h as f32),
                )),
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| content = frame(ctx, p, t, &setter, spec, scope, &Meters::new()));
        }
        content
    }

    #[test]
    fn eq_curve_matches_band_gains() {
        for f in [20.0, 200.0, 1000.0, 4000.0, 20_000.0] {
            assert!(eq_db(f, 0.0, 0.0, 0.0).abs() < 1e-3, "unity at {f}");
        }
        assert!((eq_db(1.0, 6.0, 0.0, -3.0) - 6.0).abs() < 0.05);
        assert!((eq_db(1.0e6, 6.0, 0.0, -3.0) + 3.0).abs() < 0.05);
    }

    #[test]
    fn layout_fits_the_window() {
        let p = NeuralMasterParams::default();
        let (w, h) = p.editor_state.size();
        let content = content_rect(&p, &demo_telemetry(), &Spectrum::new(), &Vectorscope::new());
        // 12 px frame margin on every side.
        assert!(
            content.right() <= w as f32 - 12.0 + 0.5 && content.bottom() <= h as f32 - 12.0 + 0.5,
            "content {content:?} overflows {w}x{h}"
        );
    }

    #[test]
    fn dragging_an_eq_node_sets_one_gesture_on_that_band() {
        let (p, t, spec, scope) = (
            NeuralMasterParams::default(),
            demo_telemetry(),
            Spectrum::new(),
            Vectorscope::new(),
        );
        let (w, h) = p.editor_state.size();
        let ctx = egui::Context::default();
        style(&ctx);
        let gui = StubGui::default();
        let setter = ParamSetter::new(&gui);
        let step = |events: Vec<egui::Event>| {
            let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(w as f32, h as f32));
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                frame(ctx, &p, &t, &setter, &spec, &scope, &Meters::new());
            });
        };
        step(vec![]);
        step(vec![]);
        let node = ctx
            .read_response(egui::Id::new(("eq-node", 0)))
            .unwrap()
            .rect
            .center();
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        let up = |px: f32| pos2(node.x, node.y - px);
        step(vec![egui::Event::PointerMoved(node), button(node, true)]);
        step(vec![egui::Event::PointerMoved(up(20.0))]);
        step(vec![egui::Event::PointerMoved(up(40.0))]);
        step(vec![button(up(40.0), false)]);

        let log = gui.log.lock().unwrap();
        let low = p.low_db.as_ptr();
        let kinds: Vec<_> = log.iter().filter(|c| c.1 == low).map(|c| c.0).collect();
        assert_eq!(kinds.first(), Some(&"begin"), "{kinds:?}");
        assert_eq!(kinds.last(), Some(&"end"), "{kinds:?}");
        assert_eq!(kinds.iter().filter(|k| **k == "begin").count(), 1);
        assert!(
            log.iter().all(|c| c.1 == low),
            "only the low band may change"
        );
        // 40 px above 0 dB on a 190 px (ANALYZER_H) display with +-15 dB: 6.3 dB on a -12..12 range.
        let last = log.iter().rev().find(|c| c.0 == "set").unwrap().2;
        assert!(
            (last - (40.0 / 95.0 * 15.0 + 12.0) / 24.0).abs() < 0.01,
            "{last}"
        );
    }
}
