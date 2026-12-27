use crate::meters::{self, Meters};
use crate::spectrum::{self, Spectrum};
use crate::vectorscope::{self, Vectorscope};
use crate::{NeuralTrackParams, ReferenceTarget, Telemetry, HIST_LEN};
use neural_track_dsp::diagnose::{Code, MAX_FINDINGS};
use neural_track_dsp::tone::{CENTERS, N_BANDS};
use neural_track_dsp::{
    bands_response_db, Analyzer, ToneMeter, DEFAULT_TARGET_DB,
};
use neural_track_link::{now_ms, Link, Reading, DEFAULT_NAME, ROLES};
use nice_plug::context::gui::GuiContext;
use nice_plug::editor::{dpi::LogicalSize, SizeConstraints};
use nice_plug::prelude::*;
use nice_plug_egui::{
    create_egui_editor, EguiEditor, EguiEditorState, EguiNiceSettings, NiceEguiApp,
    RepaintNotifier,
};
use egui::{
    self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2,
};
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

// Midnight glass & neon palette inspired by Flux Pure Analyzer.
const BG: Color32 = Color32::from_rgb(0x06, 0x08, 0x0c);
const WELL: Color32 = Color32::from_rgb(0x03, 0x05, 0x08);
const PANEL: Color32 = Color32::from_rgb(0x0e, 0x12, 0x1a);
const PANEL_TOP: Color32 = Color32::from_rgb(0x16, 0x1c, 0x28);
const EDGE: Color32 = Color32::from_rgb(0x22, 0x2b, 0x3a);
const SPECULAR: Color32 = Color32::from_rgb(0x3a, 0x47, 0x5e);
const TEXT: Color32 = Color32::from_rgb(0xe8, 0xee, 0xf7);
const DIM: Color32 = Color32::from_rgb(0x78, 0x85, 0x99);

const CYAN: Color32 = Color32::from_rgb(0x00, 0xe5, 0xff);
const EMERALD: Color32 = Color32::from_rgb(0x14, 0xf1, 0x95);
const AMBER: Color32 = Color32::from_rgb(0xff, 0xb8, 0x4d);
const YELLOW: Color32 = Color32::from_rgb(0xf7, 0xd1, 0x54);
const CRIMSON: Color32 = Color32::from_rgb(0xff, 0x38, 0x64);

/// Trace colour of the spectra: cooler and dimmer than CYAN, so the EQ curve stays in front.
const SPEC: Color32 = Color32::from_rgb(0x6f, 0x8c, 0xc4);

// Type scale. BRAND, TITLE, VALUE, LABEL, CAPTION; nothing in the editor is smaller.
const BRAND: f32 = 18.0;
const VALUE: f32 = 13.0;
const TITLE: f32 = 12.0;
const LABEL: f32 = 11.0;
const CAPTION: f32 = 10.5;

// Spacing is a multiple of 4.
const MARGIN: f32 = 16.0;
const PAD: f32 = 12.0;
const GAP: f32 = 8.0;

const RAIL_W: f32 = 196.0;
const METER_H: f32 = 294.0;
const KNOB_ROW_H: f32 = 108.0;
/// Content height of the three cards in the bottom row, so their edges line up.
const BOTTOM_H: f32 = 136.0;
const ANALYZER_H: f32 = 256.0;
const SCOPE_W: f32 = 220.0;
/// Drawn height of pills and buttons, and the smallest click target around any control.
const CONTROL_H: f32 = 24.0;
const HIT: f32 = 32.0;

fn load(field: &AtomicF32) -> f32 {
    field.load(Ordering::Relaxed)
}

/// Logical editor window size; fixed, so the layout tests check the real window.
pub(crate) const SIZE: (f64, f64) = (1060.0, 860.0);

pub struct NeuralTrackEditor {
    gui_ctx: Option<GuiContext>,
    params: Arc<NeuralTrackParams>,
    telemetry: Arc<Telemetry>,
    reference: Arc<ReferenceTarget>,
    spectrum: Spectrum,
    spec_in: Spectrum,
    scope: Vectorscope,
    meters: Meters,
    tracks: TrackLink,
    /// Set for the frame after a host resize was adopted into the zoom.
    resize_pending: bool,
    /// Time since the meters and spectra last advanced (s), and whether they were still moving.
    since_advance: f32,
    active: bool,
    idle_wake: IdleWake,
}

/// Shortest time between two analysis steps (s): one per frame at 60 Hz, every other at 120 Hz.
const MIN_ADVANCE_S: f32 = 0.012;

/// Polls for new audio while nothing on screen moves. baseview neither cancels nor merges delayed
/// redraws, so asking on every frame would start one more endless timer per mouse event.
#[derive(Default)]
struct IdleWake {
    /// egui time at which the pending timer fires.
    at: f64,
}

impl IdleWake {
    const INTERVAL_S: f64 = 0.2;

    /// Whether to start a timer now. Slack: the timer may fire a little early.
    fn due(&mut self, now: f64) -> bool {
        let due = now >= self.at - 0.01;
        if due {
            self.at = now + Self::INTERVAL_S;
        }
        due
    }
}

impl NeuralTrackEditor {
    /// Step the meters, spectra and scope by `dt`. Returns whether they are still moving.
    fn advance(&mut self, dt: f32) -> bool {
        self.since_advance += dt;
        if self.since_advance < MIN_ADVANCE_S {
            return self.active;
        }
        let dt = std::mem::take(&mut self.since_advance);
        // No short circuit: every one of them has to advance.
        self.active = self.spectrum.update(&self.telemetry, dt)
            | self.spec_in.update_input(&self.telemetry, dt)
            | self.scope.update(&self.telemetry, dt)
            | self.meters.step(
                amp_db(load(&self.telemetry.peak_in)),
                amp_db(load(&self.telemetry.peak_out)),
                20.0 * load(&self.telemetry.limiter_gain).max(1e-6).log10(),
                dt,
            );
        self.active
    }

    fn schedule_repaint(&mut self, ctx: &egui::Context, active: bool) {
        if active {
            ctx.request_repaint();
        } else if !ctx.has_requested_repaint() && self.idle_wake.due(ctx.input(|i| i.time)) {
            ctx.request_repaint_after(Duration::from_secs_f64(IdleWake::INTERVAL_S));
        }
    }
}

impl NiceEguiApp for NeuralTrackEditor {
    fn build(
        &mut self,
        egui_ctx: egui::Context,
        nice_gui_ctx: GuiContext,
        _frame: &mut nice_plug_egui::Frame,
    ) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        style(&egui_ctx);
        // The window is created at `SIZE * zoom` already (see `editor_state` in `NeuralTrack`),
        // so the zoom is left alone here: `window_fits_zoom` derives it from the real window size.
        self.gui_ctx = Some(nice_gui_ctx);
        Ok(())
    }

    fn editor_closed(&mut self) {
        self.gui_ctx = None;
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut nice_plug_egui::Frame) {
        if self.gui_ctx.is_none() {
            return;
        }
        // The meters, spectra and scope animate from audio-thread data, which egui cannot see change.
        // `stable_dt` is a guess after a delayed repaint, so take the measured time.
        let dt = ui.ctx().input(|i| i.unstable_dt.min(0.25));
        let active = self.advance(dt);
        self.schedule_repaint(ui.ctx(), active);
        let Some(gui_ctx) = self.gui_ctx.as_ref() else {
            return;
        };
        let tracks = self.tracks.readings(now_ms());
        let setter = gui_ctx.param_setter();
        let fits = window_fits_zoom(ui, &self.params, &mut self.resize_pending);
        frame(
            ui,
            &self.params,
            &self.telemetry,
            &self.reference,
            &setter,
            &self.spectrum,
            &self.spec_in,
            &self.scope,
            &self.meters,
            &tracks,
        );
        if fits {
            resize_corner(ui, &self.params);
        }
    }
}

pub(crate) const ZOOM_RANGE: (f32, f32) = (0.75, 2.0);

fn base_size() -> egui::Vec2 {
    vec2(SIZE.0 as f32, SIZE.1 as f32)
}

/// True while the window is exactly `SIZE * zoom`, which is what the fixed layout and the corner
/// drag both assume. A host may resize the window behind our back (its own grip, a restored
/// session), so adopt that size as the new zoom and let the window catch up. Returns `false` on the
/// frames that change the zoom, so the corner drag does not fight the host.
fn window_fits_zoom(ui: &mut Ui, p: &NeuralTrackParams, pending: &mut bool) -> bool {
    let screen = ui.ctx().content_rect();
    let zoom = ui.ctx().zoom_factor();
    // A pending frame is the one after an adopted resize: the window still holds the old zoom, so
    // ask for `SIZE * zoom` again instead of reading the mismatch as another host resize.
    if *pending {
        *pending = false;
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::InnerSize(base_size()));
        return false;
    }
    // The layout is width-driven, so the width is the invariant that keeps egui-baseview's own
    // resize request (`screen * new zoom`) equal to the window the user dragged.
    if (screen.width() - SIZE.0 as f32).abs() <= 1.0 || screen.width() < 1.0 {
        return true;
    }
    let fitted = (screen.width() * zoom / SIZE.0 as f32).clamp(ZOOM_RANGE.0, ZOOM_RANGE.1);
    if (fitted - zoom).abs() > 0.005 {
        ui.ctx().set_zoom_factor(fitted);
        *pending = true;
        if let Ok(mut saved) = p.editor_zoom.lock() {
            *saved = fitted;
        }
    } else {
        // InnerSize is scaled by the zoom factor at the end of the frame, so the base size asks
        // for exactly `SIZE * zoom`.
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::InnerSize(base_size()));
    }
    false
}

/// Window zoom for a pointer `x` (in points at zoom `zoom`) dragged from the bottom-right corner.
fn zoom_for_pointer(x: f32, zoom: f32) -> f32 {
    // Steps of 1 % keep the host from resizing the window on every sub-pixel move.
    ((x * zoom / SIZE.0 as f32) * 100.0).round().clamp(ZOOM_RANGE.0 * 100.0, ZOOM_RANGE.1 * 100.0) / 100.0
}

/// Drag handle in the bottom-right corner. The layout is fixed, so resizing scales the whole
/// editor: egui-baseview resizes the window to `SIZE * zoom` when the zoom factor changes, and the
/// host honors that request because the editor declares itself resizable.
fn resize_corner(ui: &mut Ui, p: &NeuralTrackParams) {
    let screen = ui.ctx().content_rect();
    let rect = Rect::from_min_max(screen.max - vec2(18.0, 18.0), screen.max);
    let resp = ui
        .interact(rect, egui::Id::unique("resize-corner"), Sense::drag())
        .on_hover_cursor(egui::CursorIcon::ResizeNwSe);
    if let Some(pos) = resp.interact_pointer_pos().filter(|_| resp.dragged()) {
        let zoom = zoom_for_pointer(pos.x, ui.ctx().zoom_factor());
        ui.ctx().set_zoom_factor(zoom);
        if let Ok(mut saved) = p.editor_zoom.lock() {
            *saved = zoom;
        }
    }
    nice_plug_egui::resizable_window::paint_resize_corner(ui, &resp);
}

pub(crate) fn create(
    params: Arc<NeuralTrackParams>,
    telemetry: Arc<Telemetry>,
    reference: Arc<ReferenceTarget>,
    editor_state: Arc<EguiEditorState>,
    repaint_notifier: RepaintNotifier,
) -> Option<EguiEditor<NeuralTrackEditor>> {
    // The layout never reflows: the editor scales between 75 % and 200 %, and the host needs to
    // know that so it honors the corner drag's resize request instead of leaving the window behind
    // while the content grows.
    let resize_hint = ResizeHint {
        can_resize: true,
        can_resize_horizontally: true,
        can_resize_vertically: true,
        preserve_aspect_ratio: true,
        aspect_ratio_width: SIZE.0 as u32,
        aspect_ratio_height: SIZE.1 as u32,
        size_constraints: SizeConstraints::Logical {
            min_size: Some(LogicalSize::new(
                SIZE.0 as f32 * ZOOM_RANGE.0,
                SIZE.1 as f32 * ZOOM_RANGE.0,
            )),
            max_size: Some(LogicalSize::new(
                SIZE.0 as f32 * ZOOM_RANGE.1,
                SIZE.1 as f32 * ZOOM_RANGE.1,
            )),
        },
    };
    create_egui_editor(
        editor_state,
        repaint_notifier,
        EguiNiceSettings::new().with_resize_hint(resize_hint),
        NeuralTrackEditor {
            gui_ctx: None,
            params,
            telemetry,
            reference,
            spectrum: Spectrum::new(),
            spec_in: Spectrum::new(),
            scope: Vectorscope::new(),
            meters: Meters::new(),
            tracks: TrackLink::default(),
            resize_pending: false,
            since_advance: 0.0,
            active: true,
            idle_wake: IdleWake::default(),
        },
    )
}

fn style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG;
    visuals.override_text_color = Some(TEXT);
    visuals.widgets.noninteractive.bg_fill = PANEL;
    visuals.widgets.noninteractive.bg_stroke.color = EDGE;
    visuals.selection.bg_fill = CYAN.gamma_multiply(0.32);
    ctx.set_visuals(visuals);
    // Selectable labels would swallow drags and show a text cursor.
    ctx.all_styles_mut(|style| style.interaction.selectable_labels = false);
}

/// One GUI frame. Returns the rect the content occupies, so a test can check it fits the window.
#[allow(clippy::too_many_arguments)]
fn frame(
    ui: &mut egui::Ui,
    p: &NeuralTrackParams,
    t: &Telemetry,
    reference: &ReferenceTarget,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    spec_in: &Spectrum,
    scope: &Vectorscope,
    meters: &Meters,
    tracks: &[Reading],
) -> Rect {
    egui::CentralPanel::default()
        .frame(egui::Frame::default().fill(BG).inner_margin(MARGIN))
        .show(ui, |ui| {
            draw(ui, p, t, reference, setter, spec, spec_in, scope, meters, tracks);
            // The panel stretches min_rect over the whole window, so the cursor is the real bottom.
            Rect::from_min_max(
                ui.min_rect().min,
                pos2(ui.min_rect().right(), ui.cursor().top()),
            )
        })
        .inner
}

fn small(text: impl Into<String>, color: Color32) -> RichText {
    RichText::new(text).size(LABEL).color(color)
}

/// Clicks land on at least `HIT` points around `rect`, whatever size it is drawn at.
fn hit_area(rect: Rect) -> Rect {
    rect.expand2(((Vec2::splat(HIT) - rect.size()) * 0.5).max(Vec2::ZERO))
}

/// Ring around the control that has keyboard focus (Tab moves it).
fn focus_ring(ui: &Ui, resp: &egui::Response, rect: Rect) {
    if resp.has_focus() {
        ui.painter().rect_stroke(rect.expand(2.0), 4.0_f32, Stroke::new(1.5_f32, TEXT), egui::StrokeKind::Outside);
    }
}

/// Vertical linear gradient rectangle mesh.
fn vgrad_rect(painter: &egui::Painter, rect: Rect, top: Color32, bot: Color32) {
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.left_bottom(), bot);
    mesh.colored_vertex(rect.right_bottom(), bot);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    painter.add(egui::Shape::mesh(mesh));
}

/// Rack card: one neutral material lit from the top. Colour stays on the controls inside.
fn card<R>(ui: &mut Ui, head: impl FnOnce(&mut Ui), add: impl FnOnce(&mut Ui) -> R) -> R {
    let resp = egui::Frame::default().inner_margin(PAD).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let bg_idx = ui.painter().add(egui::Shape::Noop);
        head(ui);
        ui.add_space(GAP);
        (bg_idx, add(ui))
    });
    let rect = resp.response.rect;
    let (bg_idx, inner) = resp.inner;

    let mut body = egui::Mesh::default();
    body.colored_vertex(rect.left_top(), PANEL_TOP);
    body.colored_vertex(rect.right_top(), PANEL_TOP);
    body.colored_vertex(rect.left_bottom(), PANEL);
    body.colored_vertex(rect.right_bottom(), PANEL);
    body.add_triangle(0, 1, 2);
    body.add_triangle(1, 3, 2);
    ui.painter().set(
        bg_idx,
        egui::Shape::Vec(vec![
            egui::Shape::mesh(body),
            egui::Shape::rect_stroke(rect, 4.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside),
            egui::Shape::line_segment(
                [pos2(rect.left() + 2.0, rect.top() + 1.0), pos2(rect.right() - 2.0, rect.top() + 1.0)],
                Stroke::new(1.0_f32, SPECULAR),
            ),
        ]),
    );
    inner
}

fn panel<R>(ui: &mut Ui, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    card(ui, |ui| drop(ui.label(RichText::new(title).size(TITLE).color(TEXT))), add)
}

/// A module card: status LED, title with a hover explanation, and bypass pill. `global_byp` dims
/// it like its own bypass does.
fn module(
    ui: &mut Ui,
    title: &str,
    tip: &str,
    bypass: &BoolParam,
    global_byp: bool,
    setter: &ParamSetter<'_>,
    add: impl FnOnce(&mut Ui, bool),
) {
    let bypassed = global_byp || bypass.value();
    let head = |ui: &mut Ui| {
        ui.horizontal(|ui| {
            let (dot, _) = ui.allocate_exact_size(vec2(8.0, CONTROL_H), Sense::hover());
            let p = ui.painter();
            if bypassed {
                p.circle_stroke(dot.center(), 2.5, Stroke::new(1.0_f32, DIM));
            } else {
                p.circle_filled(dot.center(), 4.5, CYAN.gamma_multiply(0.25));
                p.circle_filled(dot.center(), 2.5, CYAN);
            }
            ui.label(RichText::new(title).size(TITLE).color(if bypassed { DIM } else { TEXT }))
                .on_hover_text(tip);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                param_pill(ui, "BYP", bypass, CRIMSON, setter);
            });
        });
    };
    card(ui, head, |ui| fixed_height(ui, KNOB_ROW_H, |ui| add(ui, bypassed)));
}

/// Card content of a set height, so neighbouring cards end on one line.
fn fixed_height(ui: &mut Ui, height: f32, add: impl FnOnce(&mut Ui)) {
    let size = vec2(ui.available_width(), height);
    ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Min), |ui| {
        ui.set_min_size(size);
        add(ui);
    });
}

/// Equal-width knob slots without gaps, so a value like "-12.0 dB" stays on one line.
fn knob_row<const N: usize>(ui: &mut Ui, mut knob: impl FnMut(&mut Ui, usize)) {
    ui.spacing_mut().item_spacing.x = 0.0;
    ui.columns(N, |cols| {
        for (i, col) in cols.iter_mut().enumerate() {
            col.vertical_centered(|ui| knob(ui, i));
        }
    });
}

/// Illuminated control, at least `width` wide. `Some(active)` draws a toggle LED, `None` is a
/// one-shot button.
fn neon_control(
    ui: &mut Ui,
    label: &str,
    active: Option<bool>,
    enabled: bool,
    accent: Color32,
    width: f32,
) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(label.to_string(), FontId::proportional(LABEL), Color32::PLACEHOLDER);
    let led = active.is_some();
    let w = (galley.size().x + if led { 24.0 } else { 16.0 }).max(width);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (id, rect) = ui.allocate_space(vec2(w, CONTROL_H));
    let resp = ui.interact(hit_area(rect), id, sense);
    focus_ring(ui, &resp, rect);
    let p = ui.painter();
    let hovered = enabled && resp.hovered();
    let pressed = enabled && resp.is_pointer_button_down_on();
    let on = active.unwrap_or(false);

    let (fill, border) = match active {
        Some(on) if on => (
            accent.gamma_multiply(if pressed { 0.36 } else if hovered { 0.26 } else { 0.16 }),
            accent.gamma_multiply(0.85),
        ),
        Some(_) if pressed => (EDGE, SPECULAR),
        Some(_) if hovered => (PANEL_TOP, SPECULAR),
        Some(_) => (WELL, EDGE),
        None if enabled => (
            accent.gamma_multiply(if pressed { 0.44 } else if hovered { 0.30 } else { 0.18 }),
            accent.gamma_multiply(if hovered { 1.0 } else { 0.85 }),
        ),
        None => (WELL, EDGE),
    };
    p.rect_filled(rect, 3.0_f32, fill);
    p.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);

    if let Some(lit) = active {
        let dot = pos2(rect.left() + 8.0, rect.center().y);
        if lit {
            p.circle_filled(dot, 4.0, accent.gamma_multiply(0.3));
            p.circle_filled(dot, 2.2, accent);
        } else {
            p.circle_filled(dot, 2.0, DIM.gamma_multiply(0.4));
        }
    }
    let text_x = if led {
        rect.left() + 16.0
    } else {
        rect.center().x - galley.size().x * 0.5
    };
    p.galley(
        pos2(text_x, rect.center().y - galley.size().y * 0.5),
        galley,
        if on || (active.is_none() && enabled) { TEXT } else { DIM },
    );
    resp
}

fn param_pill(
    ui: &mut Ui,
    label: &str,
    param: &BoolParam,
    accent: Color32,
    setter: &ParamSetter<'_>,
) {
    let value = param.value();
    if neon_control(ui, label, Some(value), true, accent, HIT).clicked() {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, !value);
        setter.end_set_parameter(param);
    }
}

/// One-shot neon action button (no toggle LED); ignores clicks when disabled.
fn neon_button(
    ui: &mut Ui,
    label: &str,
    enabled: bool,
    accent: Color32,
    width: f32,
) -> egui::Response {
    neon_control(ui, label, None, enabled, accent, width)
}

/// Multi-pass neon stroke: outer soft bloom, mid glow, bright core.
fn glow_line(painter: &egui::Painter, pts: &[Pos2], width: f32, glow: Color32, core: Color32) {
    if pts.len() < 2 {
        return;
    }
    let owned = pts.to_vec();
    painter.add(egui::Shape::line(
        owned.clone(),
        Stroke::new(width * 3.4, glow.gamma_multiply(0.14)),
    ));
    painter.add(egui::Shape::line(
        owned.clone(),
        Stroke::new(width * 1.8, glow.gamma_multiply(0.32)),
    ));
    painter.add(egui::Shape::line(
        owned,
        Stroke::new(width, core),
    ));
}

/// Triangulates a vertex-pair strip into a mesh shape.
fn strip_mesh(mut mesh: egui::Mesh) -> egui::Shape {
    for i in 0..(mesh.vertices.len() as u32 / 2).saturating_sub(1) {
        let a = 2 * i;
        mesh.add_triangle(a, a + 1, a + 2);
        mesh.add_triangle(a + 1, a + 3, a + 2);
    }
    egui::Shape::mesh(mesh)
}

/// Spectrum fill from `base_y` up to `points`.
fn spectrum_fill(points: &[Pos2], base_y: f32, height: f32) -> egui::Shape {
    let mut mesh = egui::Mesh::default();
    let floor_col = SPEC.gamma_multiply(0.04);
    for pt in points {
        let shade = ((base_y - pt.y).max(0.0) / height).clamp(0.0, 1.0);
        let top_col = SPEC.gamma_multiply(0.12 + 0.40 * shade);
        mesh.colored_vertex(pos2(pt.x, base_y), floor_col);
        mesh.colored_vertex(*pt, top_col);
    }
    strip_mesh(mesh)
}

/// Filled area between `points` and a horizontal baseline, shaded from `base` to `color`.
fn fill_between(
    points: &[Pos2],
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
    strip_mesh(mesh)
}

fn arc_points(center: Pos2, radius: f32, a0: f32, a1: f32, steps: usize) -> Vec<Pos2> {
    (0..=steps)
        .map(|i| {
            let a = a0 + (a1 - a0) * (i as f32 / steps as f32);
            pos2(center.x + radius * a.cos(), center.y + radius * a.sin())
        })
        .collect()
}

/// Shared single-gesture drag, Shift fine-tune and double-click reset for knobs and sliders. With
/// keyboard focus the arrow keys step 1 % (Shift: finer).
fn drag_param(
    ui: &Ui,
    resp: &egui::Response,
    id_salt: &str,
    param: &FloatParam,
    delta: f32,
    sens: f32,
    setter: &ParamSetter<'_>,
) {
    let id = ui.make_persistent_id(id_salt);
    if resp.drag_started() {
        setter.begin_set_parameter(param);
        ui.ctx()
            .data_mut(|d| d.insert_temp(id, param.unmodulated_normalized_value()));
    } else if resp.double_clicked() {
        let def = param.default_normalized_value();
        setter.begin_set_parameter(param);
        ui.ctx().data_mut(|d| d.insert_temp(id, def));
        setter.set_parameter_normalized(param, def);
        setter.end_set_parameter(param);
        return;
    }
    if resp.dragged() && delta.abs() > 0.0 {
        let fine = ui.input(|i| i.modifiers.shift);
        let scale = if fine { sens * 4.0 } else { sens };
        let prev = ui
            .ctx()
            .data(|d| d.get_temp::<f32>(id))
            .unwrap_or_else(|| param.unmodulated_normalized_value());
        let next = (prev + delta / scale).clamp(0.0, 1.0);
        ui.ctx().data_mut(|d| d.insert_temp(id, next));
        setter.set_parameter_normalized(param, next);
    }
    if resp.drag_stopped() {
        setter.end_set_parameter(param);
    }
    if let Some((x, y, fine)) = arrow_keys(ui, resp) {
        key_step(param, x + y, fine, setter);
    }
}

/// Arrow presses on a focused control as `(right - left, up - down, shift)`.
fn arrow_keys(ui: &Ui, resp: &egui::Response) -> Option<(f32, f32, bool)> {
    if !resp.has_focus() || resp.dragged() {
        return None;
    }
    // Without the lock egui would take the arrows to move the focus.
    let arrows = egui::EventFilter { horizontal_arrows: true, vertical_arrows: true, ..Default::default() };
    ui.memory_mut(|m| m.set_focus_lock_filter(resp.id, arrows));
    ui.input(|i| {
        let n = |key| i.num_presses(key) as f32;
        let x = n(egui::Key::ArrowRight) - n(egui::Key::ArrowLeft);
        let y = n(egui::Key::ArrowUp) - n(egui::Key::ArrowDown);
        Some((x, y, i.modifiers.shift))
    })
}

/// Move `param` by `presses` steps of 1 % (`fine`: 0.25 %) as one gesture.
fn key_step(param: &FloatParam, presses: f32, fine: bool, setter: &ParamSetter<'_>) {
    if presses == 0.0 {
        return;
    }
    let now = param.unmodulated_normalized_value();
    let step = if !fine {
        0.01
    } else if param.preview_plain(now + 0.0025 * presses.signum()) != param.preview_plain(now) {
        0.0025
    } else {
        // 0.25 % is under the parameter's own step (0.1 dB) and would snap back, so take that one.
        (param.next_normalized_step(now, true) - now).max(now - param.previous_normalized_step(now, true))
    };
    setter.begin_set_parameter(param);
    setter.set_parameter_normalized(param, (now + presses * step).clamp(0.0, 1.0));
    setter.end_set_parameter(param);
}

/// Hardware-style illuminated rotary knob with optional AI ghost target indicator.
#[allow(clippy::too_many_arguments)]
fn rotary_knob(
    ui: &mut Ui,
    id_salt: &str,
    label: &str,
    param: &FloatParam,
    ai_plain: Option<f32>,
    accent: Color32,
    bipolar: bool,
    center_plain: f32,
    diameter: f32,
    dimmed: bool,
    setter: &ParamSetter<'_>,
) -> Rect {
    let active_col = if dimmed { DIM } else { accent };
    let col_w = diameter.max(ui.available_width().min(64.0));
    ui.allocate_ui_with_layout(vec2(col_w, diameter + 30.0), egui::Layout::top_down(egui::Align::Center), |ui| {
        ui.set_width(col_w);
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.label(RichText::new(label).size(LABEL).color(DIM));

        let (rect, resp) = ui.allocate_exact_size(vec2(diameter, diameter), Sense::click_and_drag());
        let resp = resp.on_hover_cursor(egui::CursorIcon::Grab);
        // Up or right turns it up, so a drag in any direction moves the knob.
        let delta = resp.drag_delta();
        drag_param(ui, &resp, id_salt, param, delta.x - delta.y, 140.0, setter);
        // Wheel and trackpad scroll too: a wheel notch is 5 %, and each frame's scroll is one gesture.
        let scroll = if resp.hovered() && !resp.dragged() {
            ui.input(|i| {
                i.events
                    .iter()
                    .map(|e| match e {
                        egui::Event::MouseWheel { unit, delta, .. } => {
                            let points = match unit {
                                egui::MouseWheelUnit::Point => 1.0,
                                egui::MouseWheelUnit::Line => 28.0,
                                egui::MouseWheelUnit::Page => 280.0,
                            };
                            (delta.x + delta.y) * points
                        }
                        _ => 0.0,
                    })
                    .sum::<f32>()
            })
        } else {
            0.0
        };
        if scroll != 0.0 {
            let fine = if ui.input(|i| i.modifiers.shift) { 4.0 } else { 1.0 };
            let next = (param.unmodulated_normalized_value() + scroll / (560.0 * fine)).clamp(0.0, 1.0);
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, next);
            setter.end_set_parameter(param);
        }

        let norm = param.unmodulated_normalized_value().clamp(0.0, 1.0);
        focus_ring(ui, &resp, rect);
        let a_start = 0.75 * PI;
        let a_sweep = 1.5 * PI;
        let angle = |n: f32| a_start + n.clamp(0.0, 1.0) * a_sweep;

        let p = ui.painter();
        let c = rect.center();
        let outer_r = diameter * 0.44;
        let cap_r = diameter * 0.30;
        let hovered = resp.hovered() || resp.dragged();

        for i in 0..=8 {
            let a = angle(i as f32 / 8.0);
            let p0 = pos2(c.x + (outer_r + 2.5) * a.cos(), c.y + (outer_r + 2.5) * a.sin());
            let p1 = pos2(c.x + (outer_r + 4.5) * a.cos(), c.y + (outer_r + 4.5) * a.sin());
            p.line_segment([p0, p1], Stroke::new(1.0_f32, EDGE));
        }

        let track = arc_points(c, outer_r, a_start, a_start + a_sweep, 28);
        p.add(egui::Shape::line(
            track.clone(),
            Stroke::new(3.5_f32, WELL),
        ));
        p.add(egui::Shape::line(
            track,
            Stroke::new(1.0_f32, active_col.gamma_multiply(0.16)),
        ));

        let origin_norm = if bipolar {
            param.preview_normalized(center_plain)
        } else {
            0.0
        };
        if bipolar {
            let oa = angle(origin_norm);
            let t0 = pos2(c.x + (outer_r - 2.5) * oa.cos(), c.y + (outer_r - 2.5) * oa.sin());
            let t1 = pos2(c.x + (outer_r + 3.0) * oa.cos(), c.y + (outer_r + 3.0) * oa.sin());
            p.line_segment([t0, t1], Stroke::new(1.2_f32, SPECULAR));
        }
        let (n0, n1) = (origin_norm.min(norm), origin_norm.max(norm));
        if (n1 - n0) > 0.004 {
            let arc = arc_points(c, outer_r, angle(n0), angle(n1), 24);
            glow_line(p, &arc, 2.5, active_col, active_col);
        }

        if let Some(ai) = ai_plain.filter(|_| !dimmed) {
            let an = param.preview_normalized(ai).clamp(0.0, 1.0);
            let aa = angle(an);
            let marker = pos2(c.x + (outer_r + 3.5) * aa.cos(), c.y + (outer_r + 3.5) * aa.sin());
            p.circle_filled(marker, 3.2, AMBER.gamma_multiply(0.35));
            p.circle_filled(marker, 1.8, AMBER);
        }

        if hovered {
            p.circle_filled(c, cap_r + 3.0, active_col.gamma_multiply(0.14));
        }
        p.circle_filled(c, cap_r, PANEL);
        p.circle_filled(c, cap_r - 2.0, PANEL_TOP);
        p.circle_stroke(c, cap_r - 2.5, Stroke::new(1.0_f32, BG.gamma_multiply(0.65)));
        p.circle_stroke(
            c,
            cap_r,
            Stroke::new(1.2_f32, if hovered { active_col } else { SPECULAR }),
        );

        let va = angle(norm);
        let n_in = pos2(c.x + cap_r * 0.28 * va.cos(), c.y + cap_r * 0.28 * va.sin());
        let n_out = pos2(c.x + (cap_r - 1.5) * va.cos(), c.y + (cap_r - 1.5) * va.sin());
        p.line_segment([n_in, n_out], Stroke::new(2.2_f32, if dimmed { DIM } else { TEXT }));

        let val_text = param.normalized_value_to_string(norm, true);
        ui.label(
            RichText::new(val_text)
                .monospace()
                .size(LABEL)
                .color(if dimmed { DIM } else { TEXT }),
        );
        rect
    }).inner
}

/// Horizontal slider with its readout to the right of the track. Returns the track.
fn neon_slider(
    ui: &mut Ui,
    id_salt: &str,
    param: &FloatParam,
    accent: Color32,
    width: f32,
    setter: &ParamSetter<'_>,
) -> Rect {
    let (id, rect) = ui.allocate_space(vec2(width, 16.0));
    let resp = ui
        .interact(hit_area(rect), id, Sense::click_and_drag())
        .on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
    focus_ring(ui, &resp, rect);
    drag_param(ui, &resp, id_salt, param, resp.drag_delta().x, width, setter);

    // A click without movement never triggers drag_param, so jump to the pointer here.
    // Space and Enter also count as a click, but have no position to jump to.
    let click = resp.interact_pointer_pos().filter(|_| resp.clicked() && !resp.double_clicked() && !resp.drag_stopped());
    if let Some(Pos2 { x, .. }) = click {
        let next = ((x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, next);
        setter.end_set_parameter(param);
    }

    let norm = param.unmodulated_normalized_value().clamp(0.0, 1.0);
    let p = ui.painter();
    let hovered = resp.hovered() || resp.dragged();
    p.rect_filled(rect, 3.0_f32, WELL);
    p.rect_stroke(
        rect,
        3.0_f32,
        Stroke::new(1.0_f32, if hovered { SPECULAR } else { EDGE }),
        egui::StrokeKind::Inside,
    );

    let fill_x = rect.left() + norm * rect.width();
    if norm > 0.01 {
        let fill = Rect::from_min_max(rect.min, pos2(fill_x, rect.bottom())).shrink(1.0);
        p.rect_filled(fill, 2.0_f32, accent.gamma_multiply(0.28));
        p.line_segment(
            [pos2(fill.left(), fill.bottom() - 1.0), pos2(fill.right(), fill.bottom() - 1.0)],
            Stroke::new(1.5_f32, accent),
        );
    }
    p.line_segment(
        [pos2(fill_x, rect.top() + 2.0), pos2(fill_x, rect.bottom() - 2.0)],
        Stroke::new(2.0_f32, TEXT),
    );
    let (value, _) = ui.allocate_exact_size(vec2(56.0, 16.0), Sense::hover());
    ui.painter().text(
        value.left_center(),
        Align2::LEFT_CENTER,
        param.normalized_value_to_string(norm, true),
        FontId::monospace(LABEL),
        TEXT,
    );
    rect
}

fn db_string(v: f32) -> String {
    if v >= 0.0 {
        format!("+{v:.1}")
    } else {
        format!("{v:.1}")
    }
}

fn amp_db(amplitude: f32) -> f32 {
    if amplitude > 1e-7 {
        20.0 * amplitude.log10()
    } else {
        -140.0
    }
}

fn eq_display(
    ui: &mut Ui,
    p: &NeuralTrackParams,
    t: &Telemetry,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    spec_in: &Spectrum,
) {
    const DB_RANGE: f32 = 15.0;
    const POINTS: usize = 96;
    // Band power: five SonicMaster masters sit around -25..-40 per 1/6 octave, peaking near -9.
    const SPEC_FLOOR_DB: f32 = -84.0;
    const SPEC_CEIL_DB: f32 = -6.0;
    let sample_rate = load(&t.sample_rate).max(8_000.0);

    let (rect, canvas_resp) =
        ui.allocate_exact_size(vec2(ui.available_width(), ANALYZER_H), Sense::hover());
    let painter = ui.painter_at(rect);
    vgrad_rect(&painter, rect, Color32::from_rgb(0x07, 0x0a, 0x10), WELL);
    painter.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);

    let x = |f: f32| rect.left() + (f / 20.0).ln() / 1000f32.ln() * rect.width();
    let inv_x = |px: f32| 20.0 * 1000f32.powf(((px - rect.left()) / rect.width()).clamp(0.0, 1.0));
    let y = |db: f32| rect.center().y - db / DB_RANGE * rect.height() * 0.5;
    let sy = |db: f32| {
        let frac = (db - SPEC_FLOOR_DB) / (SPEC_CEIL_DB - SPEC_FLOOR_DB);
        rect.bottom() - frac.clamp(0.0, 1.0) * rect.height()
    };
    let font = FontId::proportional(LABEL);
    let mono = FontId::monospace(LABEL);

    for decade in [10.0, 100.0, 1000.0, 10_000.0_f32] {
        for m in 1..10 {
            let f = decade * m as f32;
            if f > 20.0 && f < 20_000.0 {
                let color = if m == 1 {
                    SPECULAR.gamma_multiply(0.55)
                } else {
                    EDGE.gamma_multiply(0.45)
                };
                painter.line_segment(
                    [pos2(x(f), rect.top()), pos2(x(f), rect.bottom())],
                    Stroke::new(1.0_f32, color),
                );
            }
        }
    }
    for db in [-12.0, -6.0, 0.0, 6.0, 12.0_f32] {
        let color = if db == 0.0 {
            SPECULAR.gamma_multiply(0.8)
        } else {
            EDGE.gamma_multiply(0.7)
        };
        painter.line_segment(
            [pos2(rect.left(), y(db)), pos2(rect.right(), y(db))],
            Stroke::new(1.0_f32, color),
        );
    }

    let trace = |db: &[f32; spectrum::POINTS]| -> Vec<Pos2> {
        (0..spectrum::POINTS)
            .map(|i| pos2(x(spectrum::freq(i)), sy(db[i])))
            .collect()
    };
    let spec_pts = trace(&spec.db);
    let peak_pts = trace(&spec.peak);
    // Pre-chain (input) spectrum drawn behind the processed one, dimmer, so the effect of the
    // chain on the spectrum is visible at a glance.
    let spec_in_pts = trace(&spec_in.db);
    painter.add(egui::Shape::line(
        spec_in_pts.clone(),
        Stroke::new(1.0_f32, DIM.gamma_multiply(0.55)),
    ));
    painter.add(spectrum_fill(&spec_pts, rect.bottom(), rect.height()));

    let mut wake = egui::Mesh::default();
    for (sp, pk) in spec_pts.iter().zip(&peak_pts) {
        wake.colored_vertex(*pk, SPEC.gamma_multiply(0.09));
        wake.colored_vertex(*sp, Color32::TRANSPARENT);
    }
    painter.add(strip_mesh(wake));

    painter.add(egui::Shape::line(spec_pts, Stroke::new(1.4_f32, SPEC)));
    painter.add(egui::Shape::line(
        peak_pts,
        Stroke::new(1.0_f32, SPEC.gamma_multiply(0.5)),
    ));

    let hud_badge = |right_top: Pos2, txt: String, accent: Color32, text_col: Color32| {
        let galley = painter.layout_no_wrap(txt, mono.clone(), text_col);
        let box_rect = Rect::from_min_size(
            pos2(right_top.x - galley.size().x - 8.0, right_top.y - 2.0),
            vec2(galley.size().x + 10.0, galley.size().y + 4.0),
        );
        painter.rect_filled(box_rect, 2.5_f32, WELL.gamma_multiply(0.88));
        painter.rect_stroke(
            box_rect,
            2.5_f32,
            Stroke::new(1.0_f32, accent.gamma_multiply(0.45)),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            pos2(right_top.x - galley.size().x - 3.0, right_top.y),
            galley,
            text_col,
        );
    };

    if let Some((peak_i, &peak_db)) = spec
        .db
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
    {
        if peak_db > SPEC_FLOOR_DB + 2.0 {
            let pf = spectrum::freq(peak_i);
            let pt = pos2(x(pf), sy(peak_db));
            painter.circle_filled(pt, 5.0, SPEC.gamma_multiply(0.35));
            painter.circle_filled(pt, 2.2, TEXT);
            let f_txt = if pf >= 1000.0 {
                format!("{:.2}k", pf / 1000.0)
            } else {
                format!("{pf:.0}")
            };
            hud_badge(
                pos2(rect.right() - 36.0, rect.top() + 8.0),
                format!("PEAK {f_txt} Hz  {peak_db:.1} dB"),
                SPEC,
                TEXT,
            );
        }
    }

    let manual = neural_track_dsp::ChainParams {
        low_db: p.low_db.value(),
        mid_db: p.mid_db.value(),
        high_db: p.high_db.value(),
        low_hz: p.low_freq.value(),
        mid_hz: p.mid_freq.value(),
        mid_q: p.mid_q.value(),
        high_hz: p.high_freq.value(),
        ..Default::default()
    };
    // The fitted tone-target gains; the model itself no longer predicts EQ.
    let fitted: [f32; N_BANDS] = std::array::from_fn(|k| load(&t.eq_bands[k]));
    let eq_bypassed = p.bypass.value() || p.bypass_eq.value();
    let bands = if eq_bypassed {
        [0.0; N_BANDS]
    } else {
        fitted
    };
    // Total EQ = the user's three-band trim plus the fitted ten-band curve, both series
    // cascades, so their dB responses add.
    let curve = |g: &neural_track_dsp::ChainParams, b: &[f32; N_BANDS]| -> Vec<Pos2> {
        (0..POINTS)
            .map(|i| {
                let f = 20.0 * 1000f32.powf(i as f32 / (POINTS - 1) as f32);
                pos2(
                    x(f),
                    y((neural_track_dsp::eq_response_db(f, g, sample_rate)
                        + bands_response_db(f, b, sample_rate))
                    .clamp(-DB_RANGE, DB_RANGE)),
                )
            })
            .collect()
    };

    let applied_pts = curve(&manual, &bands);
    if !eq_bypassed {
        painter.add(fill_between(
            &applied_pts,
            y(0.0),
            CYAN.gamma_multiply(0.22),
            CYAN.gamma_multiply(0.03),
            rect.height() * 0.45,
        ));
    }
    if bands.iter().any(|g| g.abs() > 0.05) {
        let curve_pts = curve(&neural_track_dsp::ChainParams::default(), &bands);
        painter.extend(egui::Shape::dashed_line(
            &curve_pts,
            Stroke::new(3.5_f32, AMBER.gamma_multiply(0.18)),
            5.0,
            4.0,
        ));
        painter.extend(egui::Shape::dashed_line(
            &curve_pts,
            Stroke::new(1.3_f32, AMBER),
            5.0,
            4.0,
        ));
    }
    if eq_bypassed {
        painter.add(egui::Shape::line(applied_pts, Stroke::new(1.5_f32, DIM)));
    } else {
        glow_line(&painter, &applied_pts, 1.8, CYAN, Color32::from_rgb(0xb8, 0xf8, 0xff));
    }

    // Axis labels sit on a dark plate, over the traces that run through them.
    let axis_label = |pos: Pos2, align: Align2, text: String, color: Color32| {
        let galley = painter.layout_no_wrap(text, mono.clone(), color);
        let at = align.anchor_size(pos, galley.size());
        painter.rect_filled(at.expand2(vec2(2.0, 0.0)), 2.0_f32, WELL.gamma_multiply(0.9));
        painter.galley(at.min, galley, color);
    };
    for (f, label) in [
        (50.0, "50"),
        (100.0, "100"),
        (200.0, "200"),
        (500.0, "500"),
        (1000.0, "1k"),
        (2000.0, "2k"),
        (5000.0, "5k"),
        (10_000.0, "10k"),
    ] {
        axis_label(pos2(x(f), rect.bottom() - 4.0), Align2::CENTER_BOTTOM, label.to_string(), DIM);
    }
    for db in [-20.0, -40.0, -60.0_f32] {
        axis_label(pos2(rect.left() + 6.0, sy(db)), Align2::LEFT_CENTER, format!("{db:.0}"), SPEC);
    }
    for db in [-12.0, -6.0, 0.0, 6.0, 12.0_f32] {
        let text = if db == 0.0 { "0".to_string() } else { format!("{db:+.0}") };
        axis_label(pos2(rect.right() - 6.0, y(db)), Align2::RIGHT_CENTER, text, CYAN.gamma_multiply(0.75));
    }

    // Each node is a gain (up/down) and a frequency (left/right), by drag or by arrow keys; scroll on
    // the mid node sets Q.
    let nodes = [
        ("LOW", &p.low_db, &p.low_freq),
        ("MID", &p.mid_db, &p.mid_freq),
        ("HIGH", &p.high_db, &p.high_freq),
    ];
    let mut badge = None;
    for (i, (band_name, param, freq)) in nodes.into_iter().enumerate() {
        let center = pos2(x(freq.value()), y(param.value().clamp(-DB_RANGE, DB_RANGE)));
        let resp = ui
            .interact(
                Rect::from_center_size(center, Vec2::splat(HIT)),
                egui::Id::unique(("eq-node", i)),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(egui::CursorIcon::Move);
        if resp.drag_started() || resp.double_clicked() {
            setter.begin_set_parameter(param);
            setter.begin_set_parameter(freq);
        }
        if let (true, Some(pos)) = (resp.dragged(), resp.interact_pointer_pos()) {
            setter.set_parameter(
                param,
                (rect.center().y - pos.y) / (rect.height() * 0.5) * DB_RANGE,
            );
            setter.set_parameter(freq, inv_x(pos.x));
        }
        if resp.double_clicked() {
            setter.set_parameter(param, param.default_plain_value());
            setter.set_parameter(freq, freq.default_plain_value());
            if i == 1 {
                setter.begin_set_parameter(&p.mid_q);
                setter.set_parameter(&p.mid_q, p.mid_q.default_plain_value());
                setter.end_set_parameter(&p.mid_q);
            }
        }
        if resp.drag_stopped() || resp.double_clicked() {
            setter.end_set_parameter(param);
            setter.end_set_parameter(freq);
        }
        if i == 1 && resp.hovered() && !resp.dragged() {
            let scroll = ui.input(|inp| {
                inp.events
                    .iter()
                    .map(|e| match e {
                        egui::Event::MouseWheel { unit, delta, .. } => {
                            delta.y * if *unit == egui::MouseWheelUnit::Point { 1.0 } else { 28.0 }
                        }
                        _ => 0.0,
                    })
                    .sum::<f32>()
            });
            if scroll != 0.0 {
                // Up narrows: 140 points double the Q.
                let q = p.mid_q.value() * (scroll / 140.0).exp2();
                setter.begin_set_parameter(&p.mid_q);
                setter.set_parameter(&p.mid_q, q);
                setter.end_set_parameter(&p.mid_q);
            }
        }
        if let Some((x, y, fine)) = arrow_keys(ui, &resp) {
            key_step(param, y, fine, setter);
            key_step(freq, x, fine, setter);
        }
        let active = resp.hovered() || resp.dragged() || resp.has_focus();
        let ring = if active { TEXT } else if eq_bypassed { DIM } else { CYAN };
        if active {
            painter.line_segment(
                [center, pos2(center.x, y(0.0))],
                Stroke::new(1.0_f32, CYAN.gamma_multiply(0.5)),
            );
        }
        painter.circle_filled(center, if active { 11.0 } else { 8.0 }, ring.gamma_multiply(0.22));
        painter.circle(
            center,
            if active { 6.5 } else { 5.0 },
            WELL,
            Stroke::new(2.0_f32, ring),
        );
        painter.circle_filled(center, 2.0, ring);
        focus_ring(ui, &resp, Rect::from_center_size(center, Vec2::splat(20.0)));
        if active {
            let f = freq.value();
            let hz = if f >= 1000.0 { format!("{:.2} kHz", f / 1000.0) } else { format!("{f:.0} Hz") };
            let mut text = format!("{band_name} {:+.1} dB  {hz}", param.value());
            if i == 1 {
                text += &format!("  Q {:.2}", p.mid_q.value());
            }
            let galley = painter.layout_no_wrap(text, mono.clone(), TEXT);
            // Above the node, or below it at the top edge, and never past the sides.
            let size = galley.size();
            let left = (center.x - size.x * 0.5).clamp(rect.left() + 4.0, rect.right() - size.x - 4.0);
            let above = center.y - 14.0 - size.y;
            let top = if above > rect.top() + 24.0 { above } else { center.y + 14.0 };
            badge = Some((pos2(left, top), galley));
        }
    }

    if let Some(hover) = canvas_resp.hover_pos() {
        if rect.contains(hover) {
            let cross_col = CYAN.gamma_multiply(0.28);
            painter.line_segment([pos2(hover.x, rect.top()), pos2(hover.x, rect.bottom())], Stroke::new(1.0_f32, cross_col));
            painter.line_segment([pos2(rect.left(), hover.y), pos2(rect.right(), hover.y)], Stroke::new(1.0_f32, cross_col));
            let hf = inv_x(hover.x);
            let spec_db_at = SPEC_CEIL_DB - ((hover.y - rect.top()) / rect.height()) * (SPEC_CEIL_DB - SPEC_FLOOR_DB);
            let eq_at = neural_track_dsp::eq_response_db(hf, &manual, sample_rate)
                + bands_response_db(hf, &bands, sample_rate);
            let f_label = if hf >= 1000.0 {
                format!("{:.2} kHz", hf / 1000.0)
            } else {
                format!("{hf:.0} Hz")
            };
            hud_badge(
                pos2(rect.right() - 36.0, rect.top() + 28.0),
                format!("{f_label}   {spec_db_at:.1} dBFS   EQ {eq_at:+.1} dB"),
                CYAN,
                TEXT,
            );
        }
    }

    // Swatches are drawn: the bundled fonts have no glyphs for them.
    let (left, top) = (rect.left() + 8.0, rect.top() + 14.0);
    let (name, color) = if eq_bypassed { ("EQ BYPASSED", DIM) } else { ("APPLIED EQ", CYAN) };
    painter.line_segment([pos2(left, top), pos2(left + 16.0, top)], Stroke::new(2.0_f32, color));
    let legend = painter.text(pos2(left + 20.0, top), Align2::LEFT_CENTER, name, font.clone(), color);
    let left = legend.right() + 12.0;
    painter.extend(egui::Shape::dashed_line(
        &[pos2(left, top), pos2(left + 16.0, top)],
        Stroke::new(2.0_f32, AMBER),
        4.0,
        2.0,
    ));
    painter.text(pos2(left + 20.0, top), Align2::LEFT_CENTER, "TONE TARGET", font, AMBER);

    if let Some((at, galley)) = badge {
        painter.rect_filled(Rect::from_min_size(at, galley.size()).expand2(vec2(4.0, 2.0)), 2.0_f32, WELL);
        painter.galley(at, galley, TEXT);
    }

    let delta = |f: f32| bands_response_db(f, &bands, sample_rate);
    let share = |field: &AtomicF32| load(field).clamp(0.0, 1.0) * 100.0;
    ui.horizontal(|ui| {
        ui.label(small(
            format!("ENERGY  Low {:.0}%  Mid {:.0}%  High {:.0}%", share(&t.low), share(&t.mid), share(&t.high)),
            DIM,
        ))
        .on_hover_text("Share of the input's energy below 200 Hz, up to 4 kHz, and above.");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(small(
                format!(
                    "TONE DELTA dB  100 Hz {:+.1}  1 kHz {:+.1}  10 kHz {:+.1}",
                    delta(100.0),
                    delta(1000.0),
                    delta(10_000.0)
                ),
                DIM,
            ))
            .on_hover_text("Left axis: spectrum in dBFS. Right axis: EQ gain in dB.");
        });
    });
}

/// Copies the model's glue/width/gain staging into the manual controls and zeroes strength. The
/// EQ knobs are left alone: tone is the fitted ten-band curve, which keeps following the
/// measurement, so there is nothing to bake into three knobs.
fn apply_ai(p: &NeuralTrackParams, t: &Telemetry, setter: &ParamSetter<'_>) {
    let set = |param: &FloatParam, value: f32| {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, value);
        setter.end_set_parameter(param);
    };
    set(&p.input_db, load(&t.ai_input));
    set(&p.glue, load(&t.ai_glue));
    set(&p.width, load(&t.ai_width));
    set(&p.output_db, load(&t.ai_output) + load(&t.target_trim_db));
    // The clip loop only adds clipping, so the baked value is whichever is larger.
    set(&p.clip, p.clip.value().max(load(&t.ai_clip)));
    set(&p.ai_strength, 0.0);
}

/// A delivery starting point. Presets only touch what the model does not decide: the loudness
/// target, the ceiling, and how hard the chain and the imager work.
struct FactoryPreset {
    name: &'static str,
    target_lufs: f32,
    ceiling_db: f32,
    ai_strength: f32,
    glue: f32,
    width: f32,
    clip: f32,
    mb_amount: f32,
    dyn_tone: f32,
}

const FACTORY_PRESETS: [FactoryPreset; 3] = [
    FactoryPreset {
        name: "STREAM",
        target_lufs: -14.0,
        ceiling_db: -1.0,
        ai_strength: 0.8,
        glue: 0.35,
        width: 1.0,
        clip: 0.2,
        mb_amount: 0.3,
        dyn_tone: 0.5,
    },
    FactoryPreset {
        name: "CLUB",
        target_lufs: -9.0,
        ceiling_db: -0.3,
        ai_strength: 0.85,
        glue: 0.6,
        width: 1.15,
        clip: 0.6,
        mb_amount: 0.5,
        dyn_tone: 0.5,
    },
    FactoryPreset {
        name: "GENTLE",
        target_lufs: -16.0,
        ceiling_db: -1.5,
        ai_strength: 0.5,
        glue: 0.1,
        width: 1.0,
        clip: 0.0,
        mb_amount: 0.1,
        dyn_tone: 0.3,
    },
];

fn apply_preset(p: &NeuralTrackParams, preset: &FactoryPreset, setter: &ParamSetter<'_>) {
    let set = |param: &FloatParam, value: f32| {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, value);
        setter.end_set_parameter(param);
    };
    set(&p.target_lufs, preset.target_lufs);
    set(&p.ceiling_db, preset.ceiling_db);
    set(&p.ai_strength, preset.ai_strength);
    set(&p.glue, preset.glue);
    set(&p.width, preset.width);
    set(&p.clip, preset.clip);
    set(&p.mb_amount, preset.mb_amount);
    set(&p.dyn_tone, preset.dyn_tone);
}

const REF_STATUS_ID: &str = "reference-status";

struct ReferenceWav {
    sample_rate: f32,
    frames: Vec<[f32; 2]>,
}

fn le_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn le_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Minimal WAV reader for the reference loader: PCM 8/16/24/32-bit, float 32 and
/// WAVE_FORMAT_EXTENSIBLE. Reads at most the first 60 s and keeps the first two channels.
fn read_reference_wav(path: &std::path::Path) -> Result<ReferenceWav, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut offset = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<(usize, usize)> = None;
    while offset + 8 <= b.len() {
        let id = &b[offset..offset + 4];
        let size = le_u32(&b, offset + 4) as usize;
        let start = offset + 8;
        let end = (start + size).min(b.len());
        if id == b"fmt " && end >= start + 16 {
            let mut tag = le_u16(&b, start);
            if tag == 0xFFFE && end >= start + 26 {
                tag = le_u16(&b, start + 24);
            }
            fmt = Some((
                tag,
                le_u16(&b, start + 2),
                le_u32(&b, start + 4),
                le_u16(&b, start + 14),
            ));
        } else if id == b"data" {
            data = Some((start, end));
        }
        offset = start + size + (size & 1);
    }
    let (tag, channels, sample_rate, bits) = fmt.ok_or("missing fmt chunk")?;
    let (start, end) = data.ok_or("missing data chunk")?;
    if !(1..=2).contains(&channels) {
        return Err(format!("unsupported channel count {channels}"));
    }
    if !(8_000..=384_000).contains(&sample_rate) {
        return Err(format!("unsupported sample rate {sample_rate}"));
    }
    let width = (bits / 8) as usize;
    if width == 0 {
        return Err(format!("unsupported bit depth {bits}"));
    }
    let channels = channels as usize;
    let max_frames = (sample_rate as usize * 60).min((end - start) / (width * channels));
    let mut frames = Vec::with_capacity(max_frames);
    for i in 0..max_frames {
        let mut frame = [0.0f32; 2];
        for (c, slot) in frame.iter_mut().enumerate().take(channels) {
            let p = start + (i * channels + c) * width;
            *slot = match (tag, bits) {
                (3, 32) => f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]),
                (1, 8) => (b[p] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([b[p], b[p + 1]]) as f32 / 32_768.0,
                (1, 24) => {
                    let raw = (b[p] as i32) | ((b[p + 1] as i32) << 8) | ((b[p + 2] as i32) << 16);
                    let signed = if raw & 0x80_0000 != 0 {
                        raw | !0xFF_FFFF
                    } else {
                        raw
                    };
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as f32
                        / 2_147_483_648.0
                }
                _ => return Err(format!("unsupported WAV format {tag}/{bits}")),
            };
            if !slot.is_finite() {
                return Err("reference has NaN or infinite samples".into());
            }
        }
        if channels == 1 {
            frame[1] = frame[0];
        }
        frames.push(frame);
    }
    Ok(ReferenceWav {
        sample_rate: sample_rate as f32,
        frames,
    })
}

/// Measure a reference master's ten-band tone shape with the same meter the audio thread runs.
fn analyze_reference(path: &std::path::Path) -> Result<[f32; N_BANDS], String> {
    let wav = read_reference_wav(path)?;
    if wav.frames.is_empty() {
        return Err("reference has no audio".into());
    }
    let mut analyzer = Analyzer::new(wav.sample_rate);
    let mut tone = ToneMeter::new(wav.sample_rate);
    for frame in &wav.frames {
        analyzer.process_sample(frame[0], frame[1]);
        tone.process(frame[0], frame[1]);
    }
    let loudness_db = analyzer.snapshot().loudness_db;
    let bands = tone.integrated().db;
    // Finite but absurd samples can still overflow the meters, and the audio thread gets the bands.
    if !loudness_db.is_finite() || !bands.iter().all(|b| b.is_finite()) {
        return Err("reference level is out of range".into());
    }
    if loudness_db <= -39.5 {
        return Err("reference is silent or below the analyzer floor".into());
    }
    Ok(bands)
}

/// Compact ten-band target curve: one bar per band, -40 dB at the floor.
/// Ten-band sparkline over -40..0 dB per band: `target` as dim bars, `live` as a bright line so
/// the distance to the target is visible while the track plays.
fn tone_sparkline(
    ui: &mut Ui,
    target: &[f32; N_BANDS],
    live: Option<&[f32; N_BANDS]>,
    color: Color32,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(46.0, 14.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let step = rect.width() / N_BANDS as f32;
        let height = |db: f32| (rect.height() - 2.0) * ((db + 40.0) / 40.0).clamp(0.02, 1.0);
        for (k, db) in target.iter().enumerate() {
            let x = rect.left() + k as f32 * step;
            let h = height(*db);
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(x + 0.5, rect.bottom() - h),
                    pos2(x + step - 0.5, rect.bottom()),
                ),
                1.0,
                color.gamma_multiply(0.35),
            );
        }
        if let Some(live) = live {
            let points: Vec<egui::Pos2> = live
                .iter()
                .enumerate()
                .map(|(k, db)| {
                    pos2(
                        rect.left() + (k as f32 + 0.5) * step,
                        rect.bottom() - height(*db),
                    )
                })
                .collect();
            painter.add(egui::Shape::line(
                points,
                Stroke::new(1.4_f32, color),
            ));
        }
    }
    response
}

/// "31 Hz -14.5 dB ..." in two rows, for the reference tooltip.
fn band_summary(bands: &[f32; N_BANDS]) -> String {
    let mut out = String::new();
    for (k, db) in bands.iter().enumerate() {
        if k % 5 == 0 && k > 0 {
            out.push('\n');
        }
        let hz = CENTERS[k];
        if hz >= 1_000.0 {
            out.push_str(&format!("{:>5.0}k {:>6.1}  ", hz / 1_000.0, db));
        } else {
            out.push_str(&format!("{hz:>5.0}  {db:>6.1}  "));
        }
    }
    out
}

fn handle_reference_drop(
    ui: &Ui,
    p: &NeuralTrackParams,
    reference: &ReferenceTarget,
    setter: &ParamSetter<'_>,
) {
    let Some(path) = ui
        .ctx()
        .input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()))
    else {
        return;
    };
    if !path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        return;
    }
    let name = path
        .file_name()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    match analyze_reference(&path) {
        Ok(bands) => {
            reference.set(bands);
            if let Ok(mut saved) = p.reference.lock() {
                *saved = crate::encode_reference(&name, &bands);
            }
            setter.begin_set_parameter(&p.ref_match);
            setter.set_parameter(&p.ref_match, true);
            setter.end_set_parameter(&p.ref_match);
            ui.ctx()
                .data_mut(|d| d.remove::<String>(egui::Id::unique(REF_STATUS_ID)));
        }
        Err(e) => {
            ui.ctx().data_mut(|d| {
                d.insert_temp(egui::Id::unique(REF_STATUS_ID), format!("REF ERROR: {e}"));
            });
        }
    }
}


/// Meter colour at a level: emerald -> yellow from -12 dBFS -> crimson from -3 dBFS.
fn level_color(db: f32) -> Color32 {
    if db < -3.0 {
        EMERALD.lerp_to_gamma(YELLOW, ((db + 12.0) / 9.0).clamp(0.0, 1.0))
    } else {
        YELLOW.lerp_to_gamma(CRIMSON, ((db + 3.0) / 3.0).clamp(0.0, 1.0))
    }
}

const METER_COL_W: f32 = 52.0;

fn meter_column(
    ui: &mut Ui,
    label: &str,
    value: String,
    value_color: Color32,
    clip_lit: Option<bool>,
    paint: impl FnOnce(&egui::Painter, Rect),
) {
    ui.vertical(|ui| {
        ui.set_width(METER_COL_W);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(RichText::new(label).size(LABEL).color(if clip_lit == Some(true) { CRIMSON } else { DIM }));
            if let Some(lit) = clip_lit {
                let (led, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                let p = ui.painter();
                if lit {
                    p.circle_filled(led.center(), 5.0, CRIMSON.gamma_multiply(0.35));
                    p.circle_filled(led.center(), 3.5, CRIMSON);
                } else {
                    p.circle_filled(led.center(), 2.0, EDGE);
                }
            }
        });
        let (rect, _) = ui.allocate_exact_size(vec2(METER_COL_W, METER_H), Sense::hover());
        let bar = Rect::from_min_size(rect.min, vec2(24.0, METER_H));
        let painter = ui.painter_at(rect);
        painter.rect_filled(bar.expand(1.0), 2.0_f32, WELL);
        painter.rect_stroke(bar.expand(1.0), 2.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);
        paint(&painter, bar);
        ui.label(RichText::new(value).monospace().size(LABEL).color(value_color));
    });
}

fn scale_mark(painter: &egui::Painter, bar: Rect, y: f32, text: String) {
    painter.line_segment(
        [pos2(bar.left(), y), pos2(bar.right() + 2.0, y)],
        Stroke::new(1.0_f32, BG.gamma_multiply(0.6)),
    );
    painter.text(
        pos2(bar.right() + 4.0, y),
        Align2::LEFT_CENTER,
        text,
        FontId::monospace(CAPTION),
        DIM,
    );
}

fn level_strip(bar: Rect, y: impl Fn(f32) -> f32, to_db: f32, alpha: f32) -> egui::Shape {
    let mut mesh = egui::Mesh::default();
    let stops = [-60.0, -12.0, -7.5, -3.0, -1.5, 0.0_f32];
    let top = to_db.clamp(-60.0, 0.0);
    for db in stops.into_iter().filter(|d| *d < top).chain([top]) {
        let color = level_color(db).gamma_multiply(alpha);
        mesh.colored_vertex(pos2(bar.left(), y(db)), color);
        mesh.colored_vertex(pos2(bar.right(), y(db)), color);
    }
    strip_mesh(mesh)
}

fn level_meter(ui: &mut Ui, label: &str, db: f32, hold: f32) {
    let value = if hold > meters::FLOOR_DB {
        format!("{hold:.1}")
    } else {
        "--".to_string()
    };
    let clip = hold > -0.3;
    let value_color = if clip { CRIMSON } else { TEXT };
    meter_column(ui, label, value, value_color, Some(clip), |painter, bar| {
        let y = |db: f32| bar.bottom() - bar.height() * ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        painter.add(level_strip(bar, y, 0.0, 0.12));
        painter.add(level_strip(bar, y, db, 1.0));
        if db > meters::FLOOR_DB + 0.5 {
            let cap_y = y(db);
            painter.line_segment(
                [pos2(bar.left(), cap_y), pos2(bar.right(), cap_y)],
                Stroke::new(2.0_f32, TEXT.gamma_multiply(0.7)),
            );
        }
        if hold > meters::FLOOR_DB {
            let hy = y(hold);
            let hc = level_color(hold);
            painter.line_segment(
                [pos2(bar.left() - 1.0, hy), pos2(bar.right() + 1.0, hy)],
                Stroke::new(4.0_f32, hc.gamma_multiply(0.35)),
            );
            painter.line_segment(
                [pos2(bar.left(), hy), pos2(bar.right(), hy)],
                Stroke::new(2.0_f32, hc),
            );
        }
        for mark in [-6.0, -12.0, -24.0, -36.0, -48.0_f32] {
            scale_mark(painter, bar, y(mark), format!("{:.0}", -mark));
        }
    });
}

fn gr_meter(ui: &mut Ui, gr_db: f32) {
    meter_column(
        ui,
        "GR",
        format!("{gr_db:.1}"),
        if gr_db < -0.5 { AMBER } else { TEXT },
        None,
        |painter, bar| {
            let y = |d: f32| bar.top() + bar.height() * (d / 12.0).clamp(0.0, 1.0);
            painter.rect_filled(bar, 0.0_f32, AMBER.gamma_multiply(0.09));
            let bottom = y(-gr_db);
            if bottom > bar.top() + 0.5 {
                let lit = Rect::from_x_y_ranges(bar.x_range(), bar.top()..=bottom);
                vgrad_rect(painter, lit, AMBER, CRIMSON);
                painter.line_segment(
                    [pos2(bar.left(), bottom), pos2(bar.right(), bottom)],
                    Stroke::new(2.0_f32, TEXT.gamma_multiply(0.75)),
                );
            }
            for mark in [3.0, 6.0, 9.0_f32] {
                scale_mark(painter, bar, y(mark), format!("{mark:.0}"));
            }
        },
    );
}

fn history_graph(ui: &mut Ui, p: &NeuralTrackParams, t: &Telemetry) {
    const TOP_LUFS: f32 = -6.0;
    const BOTTOM_LUFS: f32 = -36.0;
    // The legend has its own row, because the target line crosses the whole plot.
    ui.horizontal(|ui| {
        for (text, color) in [("IN", DIM), ("OUT (PRE-MATCH)", CYAN), ("TARGET", AMBER)] {
            ui.label(small(text, color));
        }
    });
    let (rect, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0_f32, WELL);
    painter.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);

    let y = |lufs: f32| {
        let frac = (TOP_LUFS - lufs.clamp(BOTTOM_LUFS, TOP_LUFS)) / (TOP_LUFS - BOTTOM_LUFS);
        rect.top() + frac * rect.height()
    };
    let x = |i: usize| rect.left() + i as f32 / (HIST_LEN - 1) as f32 * rect.width();
    let mono = FontId::monospace(LABEL);
    for lufs in [-12.0, -18.0, -24.0, -30.0_f32] {
        painter.line_segment(
            [pos2(rect.left(), y(lufs)), pos2(rect.right(), y(lufs))],
            Stroke::new(1.0_f32, EDGE.gamma_multiply(0.6)),
        );
        if lufs % 12.0 == 0.0 && (lufs - p.target_lufs.value()).abs() > 4.0 {
            painter.text(
                pos2(rect.left() + 4.0, y(lufs) - 1.0),
                Align2::LEFT_BOTTOM,
                format!("{lufs:.0}"),
                mono.clone(),
                DIM,
            );
        }
    }
    let target = y(p.target_lufs.value());
    painter.extend(egui::Shape::dashed_line(
        &[pos2(rect.left(), target), pos2(rect.right(), target)],
        Stroke::new(3.0_f32, AMBER.gamma_multiply(0.2)),
        5.0,
        4.0,
    ));
    painter.extend(egui::Shape::dashed_line(
        &[pos2(rect.left(), target), pos2(rect.right(), target)],
        Stroke::new(1.2_f32, AMBER),
        5.0,
        4.0,
    ));
    let (dry, wet) = t.hist_read();
    for (series, color, glow_it) in [(dry, DIM, false), (wet, CYAN, true)] {
        let mut run: Vec<Pos2> = Vec::new();
        for (i, v) in series.into_iter().chain([-70.0]).enumerate() {
            if v > -60.0 {
                run.push(pos2(x(i), y(v)));
            } else {
                if run.len() > 1 {
                    if glow_it {
                        painter.add(fill_between(
                            &run,
                            rect.bottom(),
                            CYAN.gamma_multiply(0.22),
                            CYAN.gamma_multiply(0.02),
                            rect.height(),
                        ));
                        glow_line(&painter, &run, 1.5, CYAN, Color32::from_rgb(0xa8, 0xf8, 0xff));
                    } else {
                        painter.add(egui::Shape::line(
                            std::mem::take(&mut run),
                            Stroke::new(1.2_f32, color),
                        ));
                    }
                }
                run.clear();
            }
        }
    }
}

/// Recessed OLED metric readout tile in the I/O rail.
fn oled_metric(ui: &mut Ui, label: &str, value: String, color: Color32, alert: Option<Color32>) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 38.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 3.0_f32, WELL);
    let border = alert.unwrap_or(EDGE);
    p.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    p.text(
        pos2(rect.left() + 8.0, rect.top() + 4.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(CAPTION),
        alert.unwrap_or(DIM),
    );
    p.text(
        pos2(rect.left() + 8.0, rect.bottom() - 4.0),
        Align2::LEFT_BOTTOM,
        value,
        FontId::monospace(VALUE),
        color,
    );
    resp
}

fn rail(
    ui: &mut Ui,
    p: &NeuralTrackParams,
    t: &Telemetry,
    m: &Meters,
    setter: &ParamSetter<'_>,
) {
    let tp_db = amp_db(load(&t.true_peak));
    let over = tp_db > p.ceiling_db.value() + 0.1;

    panel(ui, "I/O METERING", |ui| {
        ui.set_width(RAIL_W - 2.0 * PAD);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            level_meter(ui, "IN", m.level[0], m.hold[0]);
            level_meter(ui, "OUT", m.level[1], m.hold[1]);
            gr_meter(ui, m.gr);
        });
        ui.add_space(4.0);
        ui.spacing_mut().item_spacing.y = 4.0;
        oled_metric(
            ui,
            "LOUDNESS*",
            format!("{:.1} LUFS", load(&t.loudness)),
            TEXT,
            None,
        );
        let unreachable = load(&t.target_unreachable) > 0.5;
        oled_metric(
            ui,
            &if unreachable {
                "TARGET · OUT OF REACH".to_string()
            } else {
                format!("TARGET · TRIM {:+.1} dB", load(&t.target_trim_db))
            },
            format!("{:.1} LUFS*", p.target_lufs.unmodulated_plain_value()),
            if unreachable { AMBER } else { CYAN },
            if unreachable { Some(AMBER.gamma_multiply(0.75)) } else { None },
        );
        let lufs = |v: f32| {
            if v > -60.0 {
                format!("{v:.1}")
            } else {
                "--".to_string()
            }
        };
        oled_metric(
            ui,
            "SHORT-TERM IN / OUT†",
            format!("{} / {}", lufs(load(&t.st_in)), lufs(load(&t.st_out))),
            TEXT,
            None,
        );
        let integrated = load(&t.out_integrated);
        oled_metric(
            ui,
            "INTEGRATED OUT*",
            if integrated > -69.0 { format!("{integrated:.1} LUFS") } else { "--".to_string() },
            TEXT,
            None,
        )
        .on_hover_text("Integrated loudness of the processed signal since playback started, before gain match and bypass.");
        let (trim_dry, trim_wet) = (load(&t.trim_dry_db), load(&t.trim_wet_db));
        let (matched, matched_color, matched_alert) = if !p.gain_match.value() {
            ("OFF".to_string(), DIM, None)
        } else if trim_wet < -0.05 {
            (format!("PROC {trim_wet:.1} dB"), CYAN, Some(CYAN.gamma_multiply(0.5)))
        } else if trim_dry < -0.05 {
            (format!("BYP {trim_dry:.1} dB"), CYAN, Some(CYAN.gamma_multiply(0.5)))
        } else {
            ("0.0 dB".to_string(), CYAN, Some(CYAN.gamma_multiply(0.5)))
        };
        oled_metric(ui, "GAIN MATCH", matched, matched_color, matched_alert);
        oled_metric(
            ui,
            if over { "TRUE PEAK** · OVER" } else { "TRUE PEAK**" },
            if tp_db > -100.0 { format!("{tp_db:.1} dBTP") } else { "--".to_string() },
            if over { CRIMSON } else { TEXT },
            if over { Some(CRIMSON) } else { None },
        );
        oled_metric(
            ui,
            "CREST FACTOR",
            format!("{:.1} dB", load(&t.crest)),
            TEXT,
            None,
        );
    });

    ui.add_space(GAP - ui.spacing().item_spacing.y);
    panel(ui, "DELIVERY", |ui| {
        ui.set_width(RAIL_W - 2.0 * PAD);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for preset in &FACTORY_PRESETS {
                let hint = format!(
                    "{:.0} LUFS · {:.1} dBTP ceiling · glue {:.0}% · width {:.2}x",
                    preset.target_lufs,
                    preset.ceiling_db,
                    preset.glue * 100.0,
                    preset.width
                );
                if neon_button(ui, preset.name, true, SPECULAR, 52.0)
                    .on_hover_text(hint)
                    .clicked()
                {
                    apply_preset(p, preset, setter);
                }
            }
        });
    });
}

/// Band name for the mix check: the extremes get the words engineers use for them.
fn band_name(band: usize) -> String {
    match band {
        0 => "Sub (31 Hz)".to_string(),
        1 => "Low end (63 Hz)".to_string(),
        8 => "Presence (8 kHz)".to_string(),
        9 => "Air (16 kHz)".to_string(),
        k => {
            let hz = CENTERS[k.min(N_BANDS - 1)];
            if hz >= 1_000.0 { format!("{:.0} kHz", hz / 1_000.0) } else { format!("{hz:.0} Hz") }
        }
    }
}

/// One finding as `(headline, short advice, full advice, colour)`; `None` for an empty slot.
fn finding_text(packed: u32, value: f32) -> Option<(String, &'static str, &'static str, Color32)> {
    let band = (packed & 0xff) as usize;
    Some(match Code::from_u8((packed >> 8) as u8)? {
        Code::BandExcess => (
            format!("{} {value:+.1} dB", band_name(band)),
            "cut in the mix",
            "More energy here than the masters carry, and more than the tone stage corrects. Cut it in the mix.",
            AMBER,
        ),
        Code::BandShort => (
            format!("{} {value:+.1} dB", band_name(band)),
            "boost in the mix",
            "Less energy here than the masters carry, and more than the tone stage corrects. Boost it in the mix.",
            YELLOW,
        ),
        Code::PhaseRisk => (
            format!("Correlation {value:.2}"),
            "check in mono",
            "The image is wider or more out of phase than real masters. Mono playback will lose energy.",
            CRIMSON,
        ),
        Code::Squashed => (
            format!("Crest {value:.1} dB"),
            "already squashed",
            "The mix has little crest left, so the target is out of reach. More level only adds limiting.",
            CRIMSON,
        ),
        Code::TargetTooHot => (
            "Target out of reach".to_string(),
            "lower the target",
            "The clipper is fully in, the limiter is at its 4 dB budget, and the output is still under target. Lower the target.",
            AMBER,
        ),
    })
}

fn mix_check(ui: &mut Ui, t: &Telemetry) {
    let progress = load(&t.mix_progress);
    let findings: Vec<_> = (0..MAX_FINDINGS)
        .filter_map(|k| finding_text(t.mix_codes[k].load(Ordering::Relaxed), load(&t.mix_values[k])))
        .collect();
    ui.spacing_mut().item_spacing.y = 4.0;
    ui.horizontal(|ui| {
        if progress < 1.0 {
            ui.label(small(format!("LISTENING {:.0}%", progress * 100.0), DIM)).on_hover_text(
                "The check averages 10 s of music before it reports. It restarts when playback starts.",
            );
        } else if findings.is_empty() {
            ui.label(small("NO MIX ISSUES", EMERALD))
                .on_hover_text("Tone, stereo image and loudness are all within what real masters show.");
        } else {
            ui.label(small("AVERAGED SINCE PLAY", DIM));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if neon_button(ui, "RESET", true, SPECULAR, HIT).clicked() {
                t.mix_reset.store(true, Ordering::Relaxed);
            }
        });
    });
    for (head, short, advice, color) in findings {
        ui.horizontal(|ui| {
            let (dot, _) = ui.allocate_exact_size(vec2(6.0, 10.0), Sense::hover());
            ui.painter().circle_filled(dot.center(), 2.5, color);
            ui.label(small(head, color));
            ui.label(small(short, DIM));
        })
        .response
        .on_hover_text(advice);
    }
}

/// The Neural Track Send slot table, opened on the GUI thread. A failed open is retried at most once a second.
#[derive(Default)]
struct TrackLink {
    link: Option<Link>,
    retry_at_ms: u64,
}

impl TrackLink {
    fn readings(&mut self, now: u64) -> Vec<Reading> {
        if self.link.is_none() && now >= self.retry_at_ms {
            self.retry_at_ms = now + 1_000;
            self.link = Link::open(DEFAULT_NAME).ok();
        }
        self.link.as_ref().map_or_else(Vec::new, |link| link.table().live(now).collect())
    }
}

const MAX_TRACK_ROWS: usize = 6;
const MAX_HINTS: usize = 4;
/// Role indices in `ROLES`.
const VOCAL: u32 = 1;
const DRUMS: u32 = 2;
const BASS: u32 = 3;
/// Indices of the 2 kHz and 4 kHz bands in `CENTERS`.
const MASK_BANDS: [usize; 2] = [6, 7];
// shortcut: hand-picked thresholds, not fit to multitrack data; replace with stats from real sessions.
const MASK_MARGIN_DB: f32 = 3.0;
const MASK_CONTRIB_DB: f32 = 6.0;
const VOCAL_UNDER_DB: f32 = 6.0;
const BASS_OVER_DRUMS_DB: f32 = 3.0;
/// Tracks at or below this are silent and make no hints; the loudness readout uses the same cut.
const SILENT_LUFS: f32 = -60.0;

fn role_name(role: u32) -> &'static str {
    ROLES.get(role as usize).copied().unwrap_or("?")
}

/// Power sum of levels given in dB, in dB.
fn sum_db(levels: impl Iterator<Item = f32>) -> f32 {
    10.0 * levels.map(|db| 10f32.powf(db / 10.0)).sum::<f32>().log10()
}

/// A track's level over the masking bands. Band shares are of the total, so LUFS plus a band's dB
/// is its level; an estimate, since LUFS is K-weighted and the band shares are not.
fn mask_db(r: &Reading) -> f32 {
    sum_db(MASK_BANDS.iter().map(|&k| r.lufs + r.bands[k]))
}

/// The loudest reading, or the loudest with `role`.
fn loudest<'a>(tracks: &[&'a Reading], role: Option<u32>) -> Option<&'a Reading> {
    tracks
        .iter()
        .copied()
        .filter(|r| role.is_none() || Some(r.role) == role)
        .max_by(|a, b| a.lufs.total_cmp(&b.lufs))
}

/// Mix hints for the live tracks: vocal masking, vocal balance, bass over drums.
fn track_hints(tracks: &[Reading]) -> Vec<String> {
    let live: Vec<&Reading> = tracks.iter().filter(|r| r.lufs > SILENT_LUFS).collect();
    let mut hints = Vec::new();
    if let Some(vocal) = loudest(&live, Some(VOCAL)) {
        let others: Vec<&Reading> = live.iter().copied().filter(|r| r.slot != vocal.slot).collect();
        let margin = mask_db(vocal) - sum_db(others.iter().map(|r| mask_db(r)));
        if margin <= MASK_MARGIN_DB {
            let loudest_mask = others.iter().map(|r| mask_db(r)).fold(f32::NEG_INFINITY, f32::max);
            let mut roles: Vec<u32> = others
                .iter()
                .filter(|r| mask_db(r) >= loudest_mask - MASK_CONTRIB_DB)
                .map(|r| r.role)
                .collect();
            roles.sort_unstable();
            roles.dedup();
            let names: Vec<&str> = roles.iter().map(|&r| role_name(r)).collect();
            hints.push(format!("Vocal masked at 2-4 kHz by {} (margin {margin:+.1} dB)", names.join(", ")));
        }
        if let Some(loud) = loudest(&others, None) {
            let gap = loud.lufs - vocal.lufs;
            if gap > VOCAL_UNDER_DB {
                hints.push(format!("Vocal {gap:.1} dB under {}", role_name(loud.role)));
            }
        }
    }
    if let (Some(bass), Some(drums)) = (loudest(&live, Some(BASS)), loudest(&live, Some(DRUMS))) {
        let gap = bass.lufs - drums.lufs;
        if gap > BASS_OVER_DRUMS_DB {
            hints.push(format!("Bass {gap:.1} dB over Drums"));
        }
    }
    hints.truncate(MAX_HINTS);
    hints
}

fn track_panel(ui: &mut Ui, tracks: &[Reading]) {
    if tracks.is_empty() {
        ui.label(RichText::new("No Neural Track Send").size(LABEL).color(TEXT));
        ui.label(small("Put Neural Track Send on tracks to compare", DIM));
        return;
    }
    // Two tracks per row keeps the panel short enough for the bottom row.
    let shown: Vec<&Reading> = tracks.iter().take(MAX_TRACK_ROWS).collect();
    egui::Grid::new("track-levels").num_columns(4).spacing([6.0, 2.0]).show(ui, |ui| {
        for pair in shown.chunks(2) {
            for r in pair {
                ui.label(small(role_name(r.role), TEXT));
                let level = if r.lufs > SILENT_LUFS { format!("{:.1} LUFS", r.lufs) } else { "--".to_string() };
                ui.label(RichText::new(level).monospace().size(LABEL).color(TEXT));
            }
            ui.end_row();
        }
    });
    if tracks.len() > MAX_TRACK_ROWS {
        ui.label(small(format!("+{} more", tracks.len() - MAX_TRACK_ROWS), DIM));
    }
    for hint in track_hints(tracks) {
        // The margin is in the tooltip: it does not fit beside a list of roles.
        let short = hint.split(" (margin").next().unwrap_or_default();
        ui.add(egui::Label::new(small(short, AMBER)).truncate()).on_hover_text(hint);
    }
}

/// Flux-style luminous goniometer & phase correlation display.
fn vectorscope_display(ui: &mut Ui, scope: &Vectorscope) {
    let (rect, _) = ui.allocate_exact_size(vec2(SCOPE_W, ANALYZER_H), Sense::hover());
    let painter = ui.painter_at(rect);
    vgrad_rect(&painter, rect, Color32::from_rgb(0x07, 0x0a, 0x10), WELL);
    painter.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);
    let font = FontId::monospace(CAPTION);

    let bar_h = 30.0;
    let plot = Rect::from_min_max(pos2(rect.left(), rect.top() + 24.0), pos2(rect.right(), rect.bottom() - bar_h));
    let radius = plot.width().min(plot.height()) * 0.5 - 16.0;
    let c = plot.center();
    let at = |x: f32, y: f32| pos2(c.x + x * radius, c.y - y * radius);

    painter.circle_filled(c, radius, EMERALD.gamma_multiply(0.025));
    let grid = Stroke::new(1.0_f32, EDGE.gamma_multiply(0.8));
    painter.circle_stroke(c, radius, Stroke::new(1.0_f32, SPECULAR.gamma_multiply(0.65)));
    painter.circle_stroke(c, radius * 0.5, grid);

    for k in 0..24 {
        let a = k as f32 * TAU / 24.0;
        let len = if k % 3 == 0 { 4.5 } else { 2.5 };
        let p0 = pos2(c.x + (radius - len) * a.cos(), c.y + (radius - len) * a.sin());
        let p1 = pos2(c.x + radius * a.cos(), c.y + radius * a.sin());
        painter.line_segment([p0, p1], Stroke::new(1.0_f32, SPECULAR.gamma_multiply(0.6)));
    }
    for (x, y) in [(0.0, 1.0), (1.0, 0.0), (FRAC_1_SQRT_2, FRAC_1_SQRT_2), (-FRAC_1_SQRT_2, FRAC_1_SQRT_2)] {
        painter.line_segment([at(-x, -y), at(x, y)], grid);
    }
    for (x, y, label) in [
        (0.0, 1.0, "M"),
        (-FRAC_1_SQRT_2, FRAC_1_SQRT_2, "L"),
        (FRAC_1_SQRT_2, FRAC_1_SQRT_2, "R"),
        (-1.0, 0.0, "+S"),
        (1.0, 0.0, "-S"),
    ] {
        painter.text(
            at(x * 1.10, y * 1.10),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            DIM,
        );
    }

    let mut mesh = egui::Mesh::default();
    let n = scope.l.len();
    let tail_start = n.saturating_sub(256);
    let mut filament: Vec<Pos2> = Vec::with_capacity(256);
    for (i, (&l, &r)) in scope.l.iter().zip(&scope.r).enumerate() {
        let (x, y) = vectorscope::point(l, r);
        let p = at((x * scope.gain).clamp(-1.0, 1.0), (y * scope.gain).clamp(-1.0, 1.0));
        let age = i as f32 / n as f32;
        let alpha = 0.04 + 0.80 * age * age;
        let col = if age < 0.55 {
            Color32::from_rgb(0x28, 0x78, 0xff).lerp_to_gamma(EMERALD, age / 0.55)
        } else {
            EMERALD.lerp_to_gamma(Color32::from_rgb(0xc8, 0xff, 0xea), (age - 0.55) / 0.45)
        };
        mesh.add_colored_rect(Rect::from_center_size(p, vec2(4.5, 4.5)), col.gamma_multiply(alpha * 0.18));
        mesh.add_colored_rect(Rect::from_center_size(p, vec2(1.6, 1.6)), col.gamma_multiply(alpha));
        if i >= tail_start {
            filament.push(p);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    if filament.len() > 1 {
        painter.add(egui::Shape::line(
            filament,
            Stroke::new(1.0_f32, EMERALD.gamma_multiply(0.20)),
        ));
    }

    painter.text(
        pos2(rect.left() + 6.0, rect.top() + 4.0),
        Align2::LEFT_TOP,
        "GONIOMETER",
        FontId::proportional(LABEL),
        TEXT,
    );
    painter.text(
        pos2(rect.right() - 6.0, rect.top() + 4.0),
        Align2::RIGHT_TOP,
        format!("AGC {:+.0} dB", 20.0 * scope.gain.log10()),
        font.clone(),
        DIM,
    );

    let corr = scope.correlation.clamp(-1.0, 1.0);
    let track = Rect::from_min_max(
        pos2(rect.left() + 22.0, rect.bottom() - 24.0),
        pos2(rect.right() - 22.0, rect.bottom() - 17.0),
    );
    painter.rect_filled(track, 2.0_f32, BG);
    painter.rect_stroke(track, 2.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);
    let cx = track.center().x;
    let x = cx + corr * track.width() * 0.5;
    let color = if corr < 0.0 {
        CRIMSON
    } else if corr < 0.3 {
        YELLOW
    } else {
        EMERALD
    };
    let bar_rect = Rect::from_x_y_ranges(cx.min(x)..=cx.max(x), (track.top() + 1.0)..=(track.bottom() - 1.0));
    painter.rect_filled(bar_rect, 1.0_f32, color);
    painter.line_segment([pos2(x, track.top() - 1.0), pos2(x, track.bottom() + 1.0)], Stroke::new(2.0_f32, TEXT));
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

/// Interactive signal flow node in the header; clicking toggles that module's bypass.
fn flow_node(
    ui: &mut Ui,
    label: &str,
    global_bypass: bool,
    bypass_param: Option<&BoolParam>,
    setter: &ParamSetter<'_>,
) {
    let mod_bypassed = bypass_param.is_some_and(|b| b.value());
    let active = !global_bypass && !mod_bypassed;
    let sense = if bypass_param.is_some() { Sense::click() } else { Sense::hover() };
    let galley = ui.painter().layout_no_wrap(label.to_string(), FontId::monospace(LABEL), Color32::PLACEHOLDER);
    let (id, rect) = ui.allocate_space(vec2((galley.size().x + 12.0).max(HIT), CONTROL_H));
    let resp = ui.interact(hit_area(rect), id, sense);
    focus_ring(ui, &resp, rect);
    let p = ui.painter();
    let hovered = resp.hovered() && bypass_param.is_some();
    let fill = match (active, hovered) {
        (true, false) => PANEL_TOP,
        (true, true) => EDGE,
        (false, false) => WELL,
        (false, true) => PANEL,
    };
    let border = if active || hovered { SPECULAR } else { EDGE };
    p.rect_filled(rect, 3.0_f32, fill);
    p.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    p.galley(
        pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5),
        galley,
        if active { TEXT } else { DIM },
    );
    if !active {
        // Struck through, so an inactive stage does not rely on colour alone.
        let y = rect.center().y;
        p.line_segment([pos2(rect.left() + 5.0, y), pos2(rect.right() - 5.0, y)], Stroke::new(1.0_f32, CRIMSON));
    }
    if let (Some(param), true) = (bypass_param, resp.clicked()) {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, !param.value());
        setter.end_set_parameter(param);
    }
}

/// Compact AI telemetry badge with a tiny centered magnitude bar.
fn ai_chip(ui: &mut Ui, width: f32, label: &str, value: String, norm: f32, active: bool) {
    let (rect, _) = ui.allocate_exact_size(vec2(width.max(40.0), 28.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 2.5_f32, WELL);
    p.rect_stroke(
        rect,
        2.5_f32,
        Stroke::new(1.0_f32, EDGE),
        egui::StrokeKind::Inside,
    );
    p.text(
        pos2(rect.left() + 5.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(CAPTION),
        DIM,
    );
    p.text(
        pos2(rect.right() - 5.0, rect.top() + 3.0),
        Align2::RIGHT_TOP,
        value,
        FontId::monospace(LABEL),
        if active { AMBER } else { DIM },
    );
    let bar = Rect::from_min_max(
        pos2(rect.left() + 5.0, rect.bottom() - 5.0),
        pos2(rect.right() - 5.0, rect.bottom() - 3.0),
    );
    p.rect_filled(bar, 1.0_f32, EDGE);
    let cx = bar.center().x;
    let x = cx + norm.clamp(-1.0, 1.0) * bar.width() * 0.5;
    p.rect_filled(
        Rect::from_x_y_ranges(cx.min(x)..=cx.max(x), bar.y_range()),
        1.0_f32,
        if active { AMBER } else { DIM },
    );
}

#[allow(clippy::too_many_arguments)]
fn draw(
    ui: &mut Ui,
    p: &NeuralTrackParams,
    t: &Telemetry,
    reference: &ReferenceTarget,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    spec_in: &Spectrum,
    scope: &Vectorscope,
    meters: &Meters,
    tracks: &[Reading],
) {
    handle_reference_drop(ui, p, reference, setter);
    let global_byp = p.bypass.value();
    let ai_on = p.ai_assist.value();
    // The persisted string is the source of truth: it survives the session and carries the name.
    let saved = p
        .reference
        .lock()
        .ok()
        .and_then(|text| crate::decode_reference(text.as_str()));
    let (ref_name, ref_bands) = match saved {
        Some((name, bands)) => (name, Some(bands)),
        None => (String::new(), reference.get()),
    };
    let ref_status = ui
        .ctx()
        .data(|d| d.get_temp::<String>(egui::Id::unique(REF_STATUS_ID)))
        .unwrap_or_default();

    ui.horizontal(|ui| {
        let (badge, _) = ui.allocate_exact_size(vec2(12.0, CONTROL_H), Sense::hover());
        let bp = ui.painter();
        let bc = if global_byp { CRIMSON } else { CYAN };
        bp.circle_filled(badge.center(), 6.0, bc.gamma_multiply(0.28));
        bp.circle_filled(badge.center(), 3.2, bc);

        ui.label(RichText::new("NEURAL TRACK").size(BRAND).color(TEXT));
        ui.add_space(4.0);
        ui.spacing_mut().item_spacing.x = 4.0;
        flow_node(ui, "EQ", global_byp, Some(&p.bypass_eq), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "DYN", global_byp, Some(&p.bypass_dyn), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "IMG", global_byp, Some(&p.bypass_img), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "MAX", global_byp, Some(&p.bypass_max), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "TP LIM", global_byp, None, setter);

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            param_pill(ui, "BYPASS", &p.bypass, CRIMSON, setter);
            param_pill(ui, "ASSISTANT", &p.ai_assist, AMBER, setter);
            param_pill(ui, "REF", &p.ref_match, AMBER, setter);
            param_pill(ui, "GAIN MATCH", &p.gain_match, CYAN, setter);
            let live: [f32; N_BANDS] = std::array::from_fn(|k| load(&t.tone[k]));
            // The analyzer reports silence as its -40 dB floor; no audio means no line to draw.
            let live = (load(&t.loudness) > -39.5).then_some(live);
            if let Some(bands) = ref_bands {
                let source = if ref_name.is_empty() {
                    "a saved reference".to_string()
                } else {
                    ref_name.clone()
                };
                tone_sparkline(ui, &bands, live.as_ref(), AMBER).on_hover_text(format!(
                    "Target curve from {source}:\n{}\n\nThe bright line is the input right now.",
                    band_summary(&bands)
                ));
                if neon_button(ui, "×", true, SPECULAR, HIT).on_hover_text("Clear reference").clicked() {
                    reference.clear();
                    if let Ok(mut saved) = p.reference.lock() {
                        saved.clear();
                    }
                    ui.ctx()
                        .data_mut(|d| d.remove::<String>(egui::Id::unique(REF_STATUS_ID)));
                }
            } else if ref_status.is_empty() && p.ref_match.value() {
                tone_sparkline(ui, &DEFAULT_TARGET_DB, live.as_ref(), AMBER).on_hover_text(
                    format!(
                        "Built-in master curve (the median of 143 SonicMaster masters):\n{}\n\n\
                         Drop a mastered WAV to replace it. The bright line is the input now.",
                        band_summary(&DEFAULT_TARGET_DB)
                    ),
                );
            } else if ref_status.is_empty() {
                ui.label(small("DROP REF WAV", DIM)).on_hover_text(format!(
                    "Drop a mastered WAV here to match its ten-band balance. Without one, REF \
                     matches the built-in master curve:\n{}",
                    band_summary(&DEFAULT_TARGET_DB)
                ));
            } else {
                ui.label(small("REF ERR", CRIMSON)).on_hover_text(ref_status);
            }
        });
    });
    ui.add_space(4.0);

    ui.horizontal_top(|ui| {
        let main_w = (ui.available_width() - RAIL_W - ui.spacing().item_spacing.x).max(240.0);
        ui.vertical(|ui| {
            ui.set_width(main_w);
            ui.horizontal_top(|ui| {
                let eq_w = (ui.available_width() - SCOPE_W - ui.spacing().item_spacing.x).max(120.0);
                ui.vertical(|ui| {
                    ui.set_width(eq_w);
                    eq_display(ui, p, t, setter, spec, spec_in);
                });
                vectorscope_display(ui, scope);
            });
            ui.add_space(4.0);

            panel(ui, if ai_on { "MASTER ASSISTANT" } else { "MASTER ASSISTANT · OFF" }, |ui| {
                ui.horizontal(|ui| {
                    ui.set_min_height(CONTROL_H);
                    ui.label(small("STRENGTH", DIM));
                    neon_slider(ui, "ai-strength", &p.ai_strength, CYAN, 120.0, setter);
                    ui.add_space(8.0);
                    ui.label(small("TARGET", DIM));
                    neon_slider(ui, "target-lufs", &p.target_lufs, AMBER, 120.0, setter);
                    ui.add_space(8.0);
                    if neon_button(ui, "APPLY AI", ai_on, CYAN, 72.0).clicked() {
                        apply_ai(p, t, setter);
                    }
                    param_pill(ui, "HOLD", &p.ai_hold, AMBER, setter);
                    let progress = load(&t.learn_progress);
                    let (status, status_col) = if progress < 0.0 {
                        ("FOLLOWING".to_string(), DIM)
                    } else if progress < 1.0 {
                        (format!("LEARN {:.0}%", progress * 100.0), AMBER)
                    } else {
                        ("HELD".to_string(), AMBER)
                    };
                    ui.label(RichText::new(status).monospace().size(LABEL).color(status_col))
                        .on_hover_text("HOLD learns from 10 s of the loudest non-silent passage, sets the suggestion once and keeps it. A section 6 dB louder for 600 ms restarts the window. Off: follows the music every 200 ms.");
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let chip_w = (ui.available_width() - 6.0 * 4.0) / 7.0;
                    let (ain, al, am, ah, ag, aw, aout) = (
                        load(&t.ai_input),
                        load(&t.ai_low),
                        load(&t.ai_mid),
                        load(&t.ai_high),
                        load(&t.ai_glue),
                        load(&t.ai_width),
                        load(&t.ai_output),
                    );
                    ai_chip(ui, chip_w, "IN", db_string(ain), ain / 12.0, ai_on);
                    ai_chip(ui, chip_w, "LOW", db_string(al), al / 12.0, ai_on);
                    ai_chip(ui, chip_w, "MID", db_string(am), am / 12.0, ai_on);
                    ai_chip(ui, chip_w, "HIGH", db_string(ah), ah / 12.0, ai_on);
                    ai_chip(ui, chip_w, "GLUE", format!("{:.0}%", ag * 100.0), ag, ai_on);
                    ai_chip(ui, chip_w, "WIDTH", format!("{aw:.2}x"), aw - 1.0, ai_on);
                    ai_chip(ui, chip_w, "OUT", db_string(aout), aout / 12.0, ai_on);
                });
            });
            ui.add_space(4.0);

            let ai_opt = |v: f32| ai_on.then_some(v);
            // Widths follow the knob count, so every value has the same room.
            let slot = (ui.available_width() - 3.0 * ui.spacing().item_spacing.x - 8.0 * PAD - 116.0) / 10.0;
            let widths = [4.0 * slot, 3.0 * slot, 116.0, 3.0 * slot].map(|w| w + 2.0 * PAD);
            ui.horizontal_top(|ui| {
                let mut cell = |w: f32, add: &mut dyn FnMut(&mut Ui)| {
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        add(ui);
                    });
                };
                cell(widths[0], &mut |ui| module(
                    ui,
                    "EQUALIZER",
                    "Low shelf, mid bell and high shelf. Drag a curve node up/down for gain and sideways for frequency; scroll the mid node for Q. DYN cuts 2, 4 and 8 kHz briefly when a moment is harsher than real masters get.",
                    &p.bypass_eq,
                    global_byp,
                    setter,
                    |ui, byp| {
                        ui.add_space(GAP);
                        knob_row::<4>(ui, |ui, i| {
                            let (id, label, param, bipolar) = [
                                ("k-low", "LOW", &p.low_db, true),
                                ("k-mid", "MID", &p.mid_db, true),
                                ("k-high", "HIGH", &p.high_db, true),
                                ("k-dyn", "DYN", &p.dyn_tone, false),
                            ][i];
                            rotary_knob(ui, id, label, param, None, CYAN, bipolar, 0.0, 48.0, byp, setter);
                        });
                    },
                ));
                cell(widths[1], &mut |ui| module(
                    ui,
                    "DYNAMICS",
                    "Input drive, a three-band compressor (split at 150 Hz and 3 kHz) and the RMS glue compressor.",
                    &p.bypass_dyn,
                    global_byp,
                    setter,
                    |ui, byp| {
                        ui.add_space(GAP);
                        knob_row::<3>(ui, |ui, i| {
                            let (id, label, param, ai, bipolar) = [
                                ("k-in", "INPUT", &p.input_db, ai_opt(load(&t.ai_input)), true),
                                ("k-mb", "MULTI", &p.mb_amount, None, false),
                                ("k-glue", "GLUE", &p.glue, ai_opt(load(&t.ai_glue)), false),
                            ][i];
                            rotary_knob(ui, id, label, param, ai, CYAN, bipolar, 0.0, 48.0, byp, setter);
                        });
                    },
                ));
                cell(widths[2], &mut |ui| module(
                    ui,
                    "IMAGER",
                    "Stereo width: 0 is mono, 1 leaves the image alone, 2 doubles side energy.",
                    &p.bypass_img,
                    global_byp,
                    setter,
                    |ui, byp| {
                        ui.add_space(GAP);
                        ui.vertical_centered(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            rotary_knob(ui, "k-width", "WIDTH", &p.width, ai_opt(load(&t.ai_width)), CYAN, true, 1.0, 48.0, byp, setter);
                            let corr = scope.correlation;
                            let (badge, bcol) = if corr < 0.0 {
                                ("PHASE RISK", CRIMSON)
                            } else if p.width.value() > 1.25 {
                                ("WIDE FIELD", DIM)
                            } else if p.width.value() < 0.5 {
                                ("NARROW / MONO", YELLOW)
                            } else {
                                ("BALANCED", DIM)
                            };
                            ui.label(small(badge, if byp { DIM } else { bcol }));
                        });
                    },
                ));
                cell(widths[3], &mut |ui| module(
                    ui,
                    "MAXIMIZER",
                    "Output gain, a soft clipper that shaves peaks before the limiter, and the true-peak lookahead limiter's ceiling.",
                    &p.bypass_max,
                    global_byp,
                    setter,
                    |ui, byp| {
                        ui.add_space(GAP);
                        knob_row::<3>(ui, |ui, i| {
                            let (id, label, param, ai, bipolar) = [
                                ("k-ceil", "CEILING", &p.ceiling_db, None, false),
                                ("k-clip", "CLIP", &p.clip, ai_opt(load(&t.ai_clip)), false),
                                ("k-out", "OUTPUT", &p.output_db, ai_opt(load(&t.ai_output)), true),
                            ][i];
                            rotary_knob(ui, id, label, param, ai, CYAN, bipolar, 0.0, 48.0, byp, setter);
                        });
                    },
                ));
            });
            ui.add_space(4.0);

            ui.columns(3, |cols| {
                panel(&mut cols[0], "SHORT-TERM LOUDNESS · 30 s†", |ui| {
                    fixed_height(ui, BOTTOM_H, |ui| history_graph(ui, p, t))
                });
                panel(&mut cols[1], "MIX CHECK", |ui| {
                    fixed_height(ui, BOTTOM_H, |ui| mix_check(ui, t))
                });
                panel(&mut cols[2], "TRACKS", |ui| {
                    fixed_height(ui, BOTTOM_H, |ui| track_panel(ui, tracks))
                });
            });
        });
        ui.vertical(|ui| rail(ui, p, t, meters, setter));
    });

    ui.label(small(
        "* BS.1770-style K-weighted gated loudness (not certified R128).  ** 4x Lanczos true-peak estimate; 2.5 ms latency reported to host.",
        DIM,
    ));
    ui.label(small(
        "† ~3 s ungated K-weighted average. Gain match attenuates the louder path without boosting. MLP 11-24-24-4, weights distilled from a synthetic teacher.",
        DIM,
    ));
}

#[cfg(test)]
#[path = "editor_snapshot.rs"]
mod snapshot;

#[cfg(test)]
mod tests {
    use super::*;

    /// Records the host calls the editor makes: `(kind, param, normalized value)`.
    #[derive(Default)]
    pub(super) struct StubGui {
        pub(super) log: std::sync::Mutex<Vec<(&'static str, ParamPtr, f32)>>,
    }
    impl nice_plug::context::gui::GuiContextInner for StubGui {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Standalone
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
        fn request_restart(&self) {}
    }

    #[test]
    fn corner_drag_scales_the_window_within_limits() {
        // Pointer at the corner of an unzoomed window keeps zoom 1.
        let w = SIZE.0 as f32;
        assert_eq!(zoom_for_pointer(w, 1.0), 1.0);
        // At zoom 1.5 the same physical spot is w / 1.5 points, so the zoom does not drift.
        assert_eq!(zoom_for_pointer(w / 1.5, 1.5), 1.0);
        assert_eq!(zoom_for_pointer(w * 1.2, 1.0), 1.2);
        assert_eq!(zoom_for_pointer(100.0, 1.0), ZOOM_RANGE.0);
        assert_eq!(zoom_for_pointer(5000.0, 1.0), ZOOM_RANGE.1);
    }

    #[test]
    fn a_host_resize_becomes_the_new_zoom() {
        let ctx = egui::Context::default();
        style(&ctx);
        let p = NeuralTrackParams::default();
        let mut pending = false;
        let (mut fits, mut commands) = (Vec::new(), Vec::new());
        // The plugin size, then a window the host widened, then the same window for the catch-up
        // frame, and finally the window as the plugin asked for it.
        for width in [SIZE.0 as f32, 1300.0, 1300.0, SIZE.0 as f32] {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(width, SIZE.1 as f32))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| fits.push(window_fits_zoom(ui, &p, &mut pending)));
            commands.push(
                out.viewport_output
                    .get(&egui::ViewportId::ROOT)
                    .map_or(0, |v| {
                        v.commands
                            .iter()
                            .filter(|c| matches!(c, egui::ViewportCommand::InnerSize(_)))
                            .count()
                    }),
            );
            out.textures_delta.clear();
        }
        assert_eq!(fits, [true, false, false, true]);
        // The resize frame asks for nothing (the zoom change does that), the catch-up frame asks
        // for the plugin size back.
        assert_eq!(commands, [0, 0, 1, 0]);
        assert!((ctx.zoom_factor() - 1300.0 / SIZE.0 as f32).abs() < 0.01);
    }

    pub(super) fn demo_telemetry() -> Telemetry {
        let t = Telemetry::default();
        let (mut rows, mut seed) = ([0.0f32; 8], 12_345u32);
        for i in 0..4096usize {
            for (k, row) in rows.iter_mut().enumerate() {
                if i % (1 << k) == 0 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *row = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                }
            }
            let bass = 0.18 * (TAU * 55.0 * i as f32 / 48_000.0).sin();
            let air = 0.05 * (TAU * 3_100.0 * i as f32 / 48_000.0).sin();
            let mid = rows.iter().sum::<f32>() * 0.06 + bass;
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
            (&t.out_integrated, -14.2),
            (&t.mix_progress, 1.0),
        ] {
            field.store(v, Ordering::Relaxed);
        }
        // The worst case for the rail: every mix-check slot filled.
        for (k, (code, band, value)) in [
            (Code::TargetTooHot, 0u32, 6.0f32),
            (Code::PhaseRisk, 0, -0.1),
            (Code::BandExcess, 0, 9.5),
            (Code::BandShort, 9, -10.0),
        ]
        .into_iter()
        .enumerate()
        {
            t.mix_codes[k].store((code as u32) << 8 | band, Ordering::Relaxed);
            t.mix_values[k].store(value, Ordering::Relaxed);
        }
        t
    }

    fn content_rect(
        p: &NeuralTrackParams,
        t: &Telemetry,
        spec: &Spectrum,
        spec_in: &Spectrum,
        scope: &Vectorscope,
        tracks: &[Reading],
    ) -> Rect {
        let (w, h) = SIZE;
        let ctx = egui::Context::default();
        style(&ctx);
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();
        let mut content = Rect::NOTHING;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(w as f32, h as f32),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| content = frame(ui, p, t, &ReferenceTarget::default(), &setter, spec, spec_in, scope, &Meters::new(), tracks));
            out.textures_delta.clear();
        }
        content
    }


    #[test]
    fn layout_fits_the_window() {
        let p = NeuralTrackParams::default();
        let (w, h) = SIZE;
        let content = content_rect(&p, &demo_telemetry(), &Spectrum::new(), &Spectrum::new(), &Vectorscope::new(), &demo_tracks());
        assert!(
            content.right() <= w as f32 - 14.0 + 0.5 && content.bottom() <= h as f32 - 14.0 + 0.5,
            "content {content:?} overflows {w}x{h}"
        );
    }

    /// A band shape with the same level in every band (sums to one in linear terms).
    const FLAT_BANDS: [f32; N_BANDS] = [-10.0; N_BANDS];
    /// Energy in the low bands and almost none at 2-4 kHz.
    const LOW_BANDS: [f32; N_BANDS] = [-4.0, -5.0, -7.0, -9.0, -12.0, -14.0, -40.0, -40.0, -40.0, -40.0];

    fn track(slot: usize, role: u32, lufs: f32, bands: [f32; N_BANDS]) -> Reading {
        Reading { slot, role, lufs, bands, age_ms: 0 }
    }

    /// Seven live tracks; the rail shows six and "+1 more", and every hint fires.
    pub(super) fn demo_tracks() -> Vec<Reading> {
        vec![
            track(0, VOCAL, -16.0, FLAT_BANDS),
            track(1, DRUMS, -14.0, FLAT_BANDS),
            track(2, BASS, -8.0, FLAT_BANDS),
            track(3, 4, -12.0, FLAT_BANDS),
            track(4, 0, -20.0, FLAT_BANDS),
            track(5, 0, -20.0, FLAT_BANDS),
            track(6, 0, -30.0, FLAT_BANDS),
        ]
    }

    #[test]
    fn demo_tracks_fire_all_three_rules() {
        assert_eq!(track_hints(&demo_tracks()).len(), 3);
    }

    #[test]
    fn masking_fires_when_two_quieter_tracks_add_up_to_the_vocal() {
        // Each other sits 4 dB under the vocal at 2-4 kHz, but together they land within 1 dB.
        let tracks = [
            track(0, VOCAL, -14.0, FLAT_BANDS),
            track(1, DRUMS, -18.0, FLAT_BANDS),
            track(2, 4, -18.0, FLAT_BANDS),
        ];
        assert_eq!(track_hints(&tracks), vec!["Vocal masked at 2-4 kHz by Drums, Music (margin +1.0 dB)"]);
    }

    #[test]
    fn masking_ignores_a_louder_track_that_is_quiet_at_2_to_4_khz() {
        let tracks = [track(0, VOCAL, -14.0, FLAT_BANDS), track(1, 4, -10.0, LOW_BANDS)];
        assert!(track_hints(&tracks).is_empty());
    }

    #[test]
    fn vocal_under_fires_past_six_db_below_the_loudest_other() {
        let tracks = [track(0, VOCAL, -20.0, FLAT_BANDS), track(1, 4, -12.0, LOW_BANDS)];
        assert_eq!(track_hints(&tracks), vec!["Vocal 8.0 dB under Music"]);
    }

    #[test]
    fn vocal_within_six_db_of_the_loudest_other_is_left_alone() {
        let tracks = [track(0, VOCAL, -15.0, FLAT_BANDS), track(1, 4, -10.0, LOW_BANDS)];
        assert!(track_hints(&tracks).is_empty());
    }

    #[test]
    fn bass_over_drums_fires_past_three_db() {
        let tracks = [track(0, DRUMS, -14.0, FLAT_BANDS), track(1, BASS, -10.0, FLAT_BANDS)];
        assert_eq!(track_hints(&tracks), vec!["Bass 4.0 dB over Drums"]);
    }

    #[test]
    fn bass_within_three_db_of_drums_is_left_alone() {
        let tracks = [track(0, DRUMS, -14.0, FLAT_BANDS), track(1, BASS, -12.0, FLAT_BANDS)];
        assert!(track_hints(&tracks).is_empty());
    }

    #[test]
    fn silent_tracks_make_no_hints() {
        // A stopped Neural Track Send still publishes; its floor must not read as a balance gap.
        let tracks = [
            track(0, VOCAL, -121.0, FLAT_BANDS),
            track(1, DRUMS, -121.0, FLAT_BANDS),
            track(2, BASS, -10.0, FLAT_BANDS),
            track(3, 4, -10.0, FLAT_BANDS),
        ];
        assert!(track_hints(&tracks).is_empty());
    }

    #[test]
    fn masking_bands_are_2_and_4_khz_and_unknown_roles_read_as_question_mark() {
        assert_eq!([CENTERS[MASK_BANDS[0]], CENTERS[MASK_BANDS[1]]], [2_000.0, 4_000.0]);
        assert_eq!((role_name(VOCAL), role_name(9)), ("Vocal", "?"));
    }

    #[test]
    fn dragging_an_eq_node_sets_one_gesture_on_that_band() {
        let (p, t, spec, scope) = (
            NeuralTrackParams::default(),
            demo_telemetry(),
            Spectrum::new(),
            Vectorscope::new(),
        );
        let (w, h) = SIZE;
        let ctx = egui::Context::default();
        style(&ctx);
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();
        let step = |events: Vec<egui::Event>| {
            let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(w as f32, h as f32));
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                frame(ui, &p, &t, &ReferenceTarget::default(), &setter, &spec, &Spectrum::new(), &scope, &Meters::new(), &[]);
            });
            out.textures_delta.clear();
        };
        step(vec![]);
        step(vec![]);
        let node = ctx
            .read_response(egui::Id::unique(("eq-node", 0)))
            .unwrap()
            .rect
            .center();
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        // Up and to the right: more gain and a higher corner.
        let to = |dx: f32, dy: f32| pos2(node.x + dx, node.y - dy);
        step(vec![egui::Event::PointerMoved(node), button(node, true)]);
        step(vec![egui::Event::PointerMoved(to(15.0, 20.0))]);
        step(vec![egui::Event::PointerMoved(to(30.0, 40.0))]);
        step(vec![button(to(30.0, 40.0), false)]);

        {
            let log = gui_inner.log.lock().unwrap();
            let (low, low_freq) = (p.low_db.as_ptr(), p.low_freq.as_ptr());
            for param in [low, low_freq] {
                let kinds: Vec<_> = log.iter().filter(|c| c.1 == param).map(|c| c.0).collect();
                assert_eq!(kinds.first(), Some(&"begin"), "{kinds:?}");
                assert_eq!(kinds.last(), Some(&"end"), "{kinds:?}");
                assert_eq!(kinds.iter().filter(|k| **k == "begin").count(), 1);
            }
            assert!(
                log.iter().all(|c| c.1 == low || c.1 == low_freq),
                "only the low band may change"
            );
            let last = |param| log.iter().rev().find(|c| c.0 == "set" && c.1 == param).unwrap().2;
            let gain = last(low);
            assert!((gain - (40.0 / (ANALYZER_H * 0.5) * 15.0 + 12.0) / 24.0).abs() < 0.01, "{gain}");
            assert!(last(low_freq) > p.low_freq.default_normalized_value() + 0.01, "{}", last(low_freq));
        }

        // Scrolling over the mid node changes only its Q.
        gui_inner.log.lock().unwrap().clear();
        let mid = ctx.read_response(egui::Id::unique(("eq-node", 1))).unwrap().rect.center();
        step(vec![egui::Event::PointerMoved(mid)]);
        step(vec![egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, 140.0),
            modifiers: Default::default(),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        }]);
        let log = gui_inner.log.lock().unwrap();
        assert!(log.iter().all(|c| c.1 == p.mid_q.as_ptr()), "only Q may change");
        let set = log.iter().find(|c| c.0 == "set").expect("scroll sets Q").2;
        assert!((p.mid_q.preview_plain(set) - 2.0 * neural_track_dsp::chain::EQ_MID_Q).abs() < 0.02, "{}", p.mid_q.preview_plain(set));
    }

    #[test]
    fn dragging_a_rotary_knob_sets_one_gesture() {
        let p = NeuralTrackParams::default();
        let ctx = egui::Context::default();
        style(&ctx);
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();
        let step_knob = |events: Vec<egui::Event>| {
            let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 200.0));
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut knob_rect = Rect::NOTHING;
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    knob_rect = rotary_knob(ui, "test-glue", "GLUE", &p.glue, None, CYAN, false, 0.0, 52.0, false, &setter);
                });
            });
            out.textures_delta.clear();
            knob_rect
        };
        step_knob(vec![]);
        let c = step_knob(vec![]).center();
        let btn = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        step_knob(vec![egui::Event::PointerMoved(c), btn(c, true)]);
        step_knob(vec![egui::Event::PointerMoved(pos2(c.x, c.y - 35.0))]);
        step_knob(vec![btn(pos2(c.x, c.y - 35.0), false)]);

        {
            let log = gui_inner.log.lock().unwrap();
            let glue = p.glue.as_ptr();
            let kinds: Vec<_> = log.iter().filter(|c| c.1 == glue).map(|c| c.0).collect();
            assert_eq!(kinds.first(), Some(&"begin"), "{kinds:?}");
            assert_eq!(kinds.last(), Some(&"end"), "{kinds:?}");
            assert_eq!(kinds.iter().filter(|k| **k == "begin").count(), 1);
            let last = log.iter().rev().find(|c| c.0 == "set").unwrap().2;
            assert!((last - 35.0 / 140.0).abs() < 0.02, "{last}");
        }

        // A sideways drag moves it as far as a vertical one.
        gui_inner.log.lock().unwrap().clear();
        step_knob(vec![egui::Event::PointerMoved(c), btn(c, true)]);
        step_knob(vec![egui::Event::PointerMoved(pos2(c.x + 35.0, c.y))]);
        step_knob(vec![btn(pos2(c.x + 35.0, c.y), false)]);
        {
            let log = gui_inner.log.lock().unwrap();
            let last = log.iter().rev().find(|c| c.0 == "set").expect("sideways drag sets").2;
            assert!((last - 35.0 / 140.0).abs() < 0.02, "{last}");
        }

        // A scroll over the knob is one small gesture.
        gui_inner.log.lock().unwrap().clear();
        step_knob(vec![egui::Event::PointerMoved(c)]);
        step_knob(vec![egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, 28.0),
            modifiers: Default::default(),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        }]);
        let log = gui_inner.log.lock().unwrap();
        let kinds: Vec<_> = log.iter().map(|c| c.0).collect();
        assert_eq!(kinds, ["begin", "set", "end"], "{kinds:?}");
        assert!(log[1].2 > 0.0 && log[1].2 < 0.1, "{}", log[1].2);
    }

    #[test]
    fn double_clicking_rotary_knob_resets_and_dragging_slider_sets_one_gesture() {
        let p = NeuralTrackParams::default();
        let ctx = egui::Context::default();
        style(&ctx);
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();
        let step = |events: Vec<egui::Event>| {
            let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(260.0, 200.0));
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut rects = (Rect::NOTHING, Rect::NOTHING);
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    rects.0 = rotary_knob(ui, "test-ceil", "CEIL", &p.ceiling_db, None, AMBER, false, 0.0, 52.0, false, &setter);
                    rects.1 = neon_slider(ui, "test-str", &p.ai_strength, CYAN, 100.0, &setter);
                });
            });
            out.textures_delta.clear();
            rects
        };
        step(vec![]);
        let (knob_rect, slider_rect) = step(vec![]);
        let kc = knob_rect.center();
        let btn = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default()
        };
        step(vec![egui::Event::PointerMoved(kc), btn(kc, true)]);
        step(vec![btn(kc, false)]);
        step(vec![btn(kc, true)]);
        step(vec![btn(kc, false)]);

        let sc = slider_rect.center();
        step(vec![egui::Event::PointerMoved(sc), btn(sc, true)]);
        step(vec![egui::Event::PointerMoved(pos2(sc.x + 20.0, sc.y))]);
        step(vec![btn(pos2(sc.x + 20.0, sc.y), false)]);

        let log = gui_inner.log.lock().unwrap();
        let ceil = p.ceiling_db.as_ptr();
        let ceil_events: Vec<_> = log.iter().filter(|c| c.1 == ceil).collect();
        assert_eq!(ceil_events.iter().map(|c| c.0).collect::<Vec<_>>(), vec!["begin", "set", "end"]);
        assert!((ceil_events[1].2 - p.ceiling_db.default_normalized_value()).abs() < 1e-6);

        let strength = p.ai_strength.as_ptr();
        let str_kinds: Vec<_> = log.iter().filter(|c| c.1 == strength).map(|c| c.0).collect();
        assert_eq!(str_kinds.first(), Some(&"begin"));
        assert_eq!(str_kinds.last(), Some(&"end"));
        assert_eq!(str_kinds.iter().filter(|k| **k == "begin").count(), 1);
        let last_str = log.iter().rev().find(|c| c.1 == strength && c.0 == "set").unwrap().2;
        assert!((last_str - (p.ai_strength.default_normalized_value() + 20.0 / 100.0)).abs() < 0.02, "{last_str}");
    }

    #[test]
    fn clicking_a_slider_jumps_to_the_pointer() {
        let p = NeuralTrackParams::default();
        let ctx = egui::Context::default();
        style(&ctx);
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();
        let step = |events: Vec<egui::Event>| {
            let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 200.0));
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut rect = Rect::NOTHING;
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    rect = neon_slider(ui, "test-click", &p.target_lufs, AMBER, 100.0, &setter);
                });
            });
            out.textures_delta.clear();
            rect
        };
        step(vec![]);
        let rect = step(vec![]);
        let at = pos2(rect.left() + 25.0, rect.center().y);
        let btn = |pressed| egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        step(vec![egui::Event::PointerMoved(at), btn(true)]);
        step(vec![btn(false)]);

        let log = gui_inner.log.lock().unwrap();
        let target = p.target_lufs.as_ptr();
        let events: Vec<_> = log.iter().filter(|c| c.1 == target).collect();
        assert_eq!(events.iter().map(|c| c.0).collect::<Vec<_>>(), vec!["begin", "set", "end"]);
        assert!((events[1].2 - 0.25).abs() < 0.02, "{:?}", events[1]);
    }

    #[test]
    fn applying_ai_bakes_in_the_target_trim() {
        let p = NeuralTrackParams::default();
        let t = Telemetry::default();
        t.ai_output.store(3.0, Ordering::Relaxed);
        t.target_trim_db.store(-4.0, Ordering::Relaxed);
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();

        apply_ai(&p, &t, &setter);

        let log = gui_inner.log.lock().unwrap();
        let output = p.output_db.as_ptr();
        let events: Vec<_> = log.iter().filter(|c| c.1 == output).collect();
        assert_eq!(events.iter().map(|c| c.0).collect::<Vec<_>>(), vec!["begin", "set", "end"]);
        assert!(
            (events[1].2 - p.output_db.preview_normalized(-1.0)).abs() < 1e-6,
            "{:?}",
            events[1]
        );
        let strength = p.ai_strength.as_ptr();
        assert_eq!(
            log.iter()
                .find(|c| c.1 == strength && c.0 == "set")
                .map(|c| c.2),
            Some(0.0)
        );
    }

    #[test]
    fn a_factory_preset_sets_the_delivery_controls() {
        let p = NeuralTrackParams::default();
        let gui_inner = Arc::new(StubGui::default());
        let gui = GuiContext::new(gui_inner.clone());
        let setter = gui.param_setter();
        let club = FACTORY_PRESETS
            .iter()
            .find(|preset| preset.name == "CLUB")
            .expect("club preset");

        apply_preset(&p, club, &setter);

        let log = gui_inner.log.lock().unwrap();
        let value_of = |param: ParamPtr| {
            log.iter()
                .find(|c| c.1 == param && c.0 == "set")
                .map(|c| c.2)
        };
        let expect = |param: &FloatParam, target: f32| {
            let got = value_of(param.as_ptr()).expect("preset must set the parameter");
            assert!(
                (param.preview_plain(got) - target).abs() < 1e-4,
                "{:?}: {} vs {target}",
                param.name(),
                param.preview_plain(got)
            );
        };
        expect(&p.target_lufs, club.target_lufs);
        expect(&p.ceiling_db, club.ceiling_db);
        expect(&p.ai_strength, club.ai_strength);
        expect(&p.glue, club.glue);
        expect(&p.width, club.width);
        expect(&p.clip, club.clip);
        expect(&p.mb_amount, club.mb_amount);
        expect(&p.dyn_tone, club.dyn_tone);
        // Presets must not touch what the model or the user already decided.
        assert_eq!(value_of(p.input_db.as_ptr()), None);
        assert_eq!(value_of(p.low_db.as_ptr()), None);
        assert_eq!(value_of(p.output_db.as_ptr()), None);
    }

    #[test]
    fn reference_reader_accepts_float_wav() {
        let path = std::env::temp_dir().join("neural-track-ref-test.wav");
        let frames = [[0.5f32, -0.5], [0.25, -0.25]];
        write_float_wav(&path, &frames, 48_000);
        let wav = read_reference_wav(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(wav.sample_rate, 48_000.0);
        assert_eq!(wav.frames, frames);
    }

    #[test]
    fn reference_analysis_measures_a_ten_band_curve() {
        let path = std::env::temp_dir().join("neural-track-ref-tone.wav");
        let frames: Vec<[f32; 2]> = (0..48_000)
            .map(|i| {
                let s = 0.3 * (TAU * 1_000.0 * i as f32 / 48_000.0).sin();
                [s, s]
            })
            .collect();
        write_float_wav(&path, &frames, 48_000);
        let bands = analyze_reference(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let peak = (0..N_BANDS)
            .max_by(|a, b| bands[*a].total_cmp(&bands[*b]))
            .unwrap();
        assert_eq!(peak, 5, "a 1 kHz tone belongs in the 1 kHz band: {bands:?}");
        assert!(bands[peak] > -6.0, "{bands:?}");
    }

    #[test]
    fn a_reference_that_could_poison_the_audio_thread_is_rejected() {
        let path = std::env::temp_dir().join("neural-track-ref-bad.wav");
        let tone: Vec<[f32; 2]> = (0..48_000).map(|i| [0.3 * (TAU * 1_000.0 * i as f32 / 48_000.0).sin(); 2]).collect();
        let check = |bad: Option<f32>, sample_rate: u32| {
            let mut frames = tone.clone();
            if let Some(bad) = bad {
                frames[24_000][1] = bad;
            }
            write_float_wav(&path, &frames, sample_rate);
            let result = analyze_reference(&path);
            std::fs::remove_file(&path).ok();
            result
        };
        assert!(check(None, 48_000).is_ok(), "the same file without the bad sample loads");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check(Some(bad), 48_000).unwrap_err().contains("NaN"), "{bad}");
        }
        // Finite but absurd: it may load, as long as the curve stays finite.
        assert!(check(Some(f32::MAX), 48_000).map_or(true, |bands| bands.iter().all(|b| b.is_finite())));
        for sample_rate in [0, 1, 7_999, 384_001, u32::MAX] {
            assert!(check(None, sample_rate).unwrap_err().contains("sample rate"), "{sample_rate}");
        }
    }

    #[test]
    fn the_editor_goes_idle_on_silence_and_wakes_on_audio() {
        let t = Arc::new(Telemetry::default());
        let mut editor = NeuralTrackEditor {
            gui_ctx: None,
            params: Arc::new(NeuralTrackParams::default()),
            telemetry: t.clone(),
            reference: Arc::new(ReferenceTarget::default()),
            spectrum: Spectrum::new(),
            spec_in: Spectrum::new(),
            scope: Vectorscope::new(),
            meters: Meters::new(),
            tracks: TrackLink::default(),
            resize_pending: false,
            since_advance: 0.0,
            active: true,
            idle_wake: IdleWake::default(),
        };
        let play = |amp: f32| {
            for i in 0..crate::SCOPE_LEN {
                let s = amp * (TAU * 1_000.0 * i as f32 / 48_000.0).sin();
                t.scope_push(s, s);
                t.scope_push_in(s, s);
            }
            t.peak_in.store(amp, Ordering::Relaxed);
            t.peak_out.store(amp, Ordering::Relaxed);
        };
        play(0.5);
        assert!(editor.advance(0.016), "audio is active");
        assert!(editor.advance(0.004), "a frame too soon keeps the last answer");

        // The host stops calling the plugin: the last picture stays, and the traces settle on it.
        assert!((0..2_000).any(|_| !editor.advance(0.016)), "settles once the audio stops");
        // The host keeps running, but on silence: the traces fall, then it goes idle again.
        play(0.0);
        assert!(editor.advance(0.016), "the traces are still falling");
        assert!((0..2_000).any(|_| { play(0.0); !editor.advance(0.05) }), "silence goes idle");
        assert!(editor.spectrum.db.iter().all(|db| *db < -100.0), "after the traces have fallen");
        play(0.5);
        assert!(editor.advance(0.2), "audio wakes it at the next poll");
    }

    #[test]
    fn idle_frames_from_input_do_not_add_timers() {
        let mut wake = IdleWake::default();
        assert!(wake.due(10.0));
        // Mouse moves between two polls find the timer already running.
        assert!((1..19).all(|i| !wake.due(10.0 + f64::from(i) * 0.01)));
        assert!(wake.due(10.2), "the timer's own frame starts the next one");
        assert!(!wake.due(10.21));
    }

    /// 32-bit IEEE float, stereo, the format the reference reader is most likely to see.
    fn write_float_wav(path: &std::path::Path, frames: &[[f32; 2]], sample_rate: u32) {
        let data_len = (frames.len() * 8) as u32;
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data_len).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&sample_rate.to_le_bytes());
        b.extend_from_slice(&sample_rate.wrapping_mul(8).to_le_bytes());
        b.extend_from_slice(&8u16.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data_len.to_le_bytes());
        for frame in frames {
            for sample in frame {
                b.extend_from_slice(&sample.to_le_bytes());
            }
        }
        std::fs::write(path, b).unwrap();
    }
}
