use crate::meters::{self, Meters};
use crate::spectrum::{self, Spectrum};
use crate::vectorscope::{self, Vectorscope};
use crate::{NeuralMasterParams, ReferenceTarget, Telemetry, HIST_LEN};
use neural_master_dsp::diagnose::{Code, MAX_FINDINGS};
use neural_master_dsp::tone::{CENTERS, N_BANDS};
use neural_master_dsp::{
    bands_response_db, Analyzer, ToneMeter, DEFAULT_TARGET_DB,
};
use nice_plug::context::gui::GuiContext;
use nice_plug::prelude::*;
use nice_plug_egui::{
    create_egui_editor, EguiEditor, EguiEditorState, EguiNiceSettings, NiceEguiApp,
    RepaintNotifier,
};
use egui::{
    self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Ui,
};
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::atomic::Ordering;
use std::sync::Arc;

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
const VIOLET: Color32 = Color32::from_rgb(0x7c, 0x6c, 0xff);
const MAGENTA: Color32 = Color32::from_rgb(0xe0, 0x40, 0xfb);
const EMERALD: Color32 = Color32::from_rgb(0x14, 0xf1, 0x95);
const AMBER: Color32 = Color32::from_rgb(0xff, 0xb8, 0x4d);
const YELLOW: Color32 = Color32::from_rgb(0xf7, 0xd1, 0x54);
const CRIMSON: Color32 = Color32::from_rgb(0xff, 0x38, 0x64);

const RAIL_W: f32 = 196.0;
const METER_H: f32 = 280.0;
const MODULE_H: f32 = 112.0;
const HIST_H: f32 = 60.0;
const ANALYZER_H: f32 = 220.0;

fn load(field: &AtomicF32) -> f32 {
    field.load(Ordering::Relaxed)
}

/// Logical editor window size; fixed, so the layout tests check the real window.
pub(crate) const SIZE: (f64, f64) = (1000.0, 800.0);

pub struct NeuralMasterEditor {
    gui_ctx: Option<GuiContext>,
    params: Arc<NeuralMasterParams>,
    telemetry: Arc<Telemetry>,
    reference: Arc<ReferenceTarget>,
    spectrum: Spectrum,
    spec_in: Spectrum,
    scope: Vectorscope,
    meters: Meters,
}

impl NiceEguiApp for NeuralMasterEditor {
    fn build(
        &mut self,
        egui_ctx: egui::Context,
        nice_gui_ctx: GuiContext,
        _frame: &mut nice_plug_egui::Frame,
    ) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        style(&egui_ctx);
        // egui-baseview resizes the window to match, as it does for a corner drag.
        if let Ok(zoom) = self.params.editor_zoom.lock() {
            egui_ctx.set_zoom_factor(zoom.clamp(ZOOM_RANGE.0, ZOOM_RANGE.1));
        }
        self.gui_ctx = Some(nice_gui_ctx);
        Ok(())
    }

    fn editor_closed(&mut self) {
        self.gui_ctx = None;
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut nice_plug_egui::Frame) {
        let Some(gui_ctx) = self.gui_ctx.as_ref() else {
            return;
        };
        // The meters, spectra and scope animate from audio-thread data, which egui cannot see change,
        // so ask for the next frame every frame. nice-plug-egui paints only on request.
        ui.ctx().request_repaint();
        let dt = ui.ctx().input(|i| i.stable_dt);
        self.spectrum.update(&self.telemetry, dt);
        self.spec_in.update_input(&self.telemetry, dt);
        self.scope.update(&self.telemetry, dt);
        self.meters.step(
            amp_db(load(&self.telemetry.peak_in)),
            amp_db(load(&self.telemetry.peak_out)),
            20.0 * load(&self.telemetry.limiter_gain).max(1e-6).log10(),
            dt,
        );
        let setter = gui_ctx.param_setter();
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
        );
        resize_corner(ui, &self.params);
    }
}

const ZOOM_RANGE: (f32, f32) = (0.75, 2.0);

/// Window zoom for a pointer `x` (in points at zoom `zoom`) dragged from the bottom-right corner.
fn zoom_for_pointer(x: f32, zoom: f32) -> f32 {
    // Steps of 1 % keep the host from resizing the window on every sub-pixel move.
    ((x * zoom / SIZE.0 as f32) * 100.0).round().clamp(ZOOM_RANGE.0 * 100.0, ZOOM_RANGE.1 * 100.0) / 100.0
}

/// Drag handle in the bottom-right corner. The layout is fixed, so resizing scales the whole
/// editor: egui-baseview resizes the window to `SIZE * zoom` when the zoom factor changes.
fn resize_corner(ui: &mut Ui, p: &NeuralMasterParams) {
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
    params: Arc<NeuralMasterParams>,
    telemetry: Arc<Telemetry>,
    reference: Arc<ReferenceTarget>,
    editor_state: Arc<EguiEditorState>,
    repaint_notifier: RepaintNotifier,
) -> Option<EguiEditor<NeuralMasterEditor>> {
    create_egui_editor(
        editor_state,
        repaint_notifier,
        EguiNiceSettings::new(),
        NeuralMasterEditor {
            gui_ctx: None,
            params,
            telemetry,
            reference,
            spectrum: Spectrum::new(),
            spec_in: Spectrum::new(),
            scope: Vectorscope::new(),
            meters: Meters::new(),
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
}

/// One GUI frame. Returns the rect the content occupies, so a test can check it fits the window.
#[allow(clippy::too_many_arguments)]
fn frame(
    ui: &mut egui::Ui,
    p: &NeuralMasterParams,
    t: &Telemetry,
    reference: &ReferenceTarget,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    spec_in: &Spectrum,
    scope: &Vectorscope,
    meters: &Meters,
) -> Rect {
    egui::CentralPanel::default()
        .frame(egui::Frame::default().fill(BG).inner_margin(12.0))
        .show(ui, |ui| {
            draw(ui, p, t, reference, setter, spec, spec_in, scope, meters);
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

/// Glass rack card with vertical metallic gradient, top specular lip and optional neon accent bar.
fn glass_panel<R>(
    ui: &mut Ui,
    accent: Option<Color32>,
    head: impl FnOnce(&mut Ui),
    add: impl FnOnce(&mut Ui) -> R,
) -> R {
    let resp = egui::Frame::default()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(9.0)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let top_idx = ui.painter().add(egui::Shape::Noop);
            head(ui);
            ui.add_space(4.0);
            let inner = add(ui);
            (top_idx, inner)
        });
    let rect = resp.response.rect;
    let (bg_idx, inner) = resp.inner;
    let p = ui.painter();

    let mut bg_shapes = Vec::with_capacity(5);
    let mut body = egui::Mesh::default();
    body.colored_vertex(rect.left_top(), PANEL_TOP);
    body.colored_vertex(rect.right_top(), PANEL_TOP);
    body.colored_vertex(rect.left_bottom(), PANEL);
    body.colored_vertex(rect.right_bottom(), PANEL);
    body.add_triangle(0, 1, 2);
    body.add_triangle(1, 3, 2);
    bg_shapes.push(egui::Shape::mesh(body));

    if let Some(c) = accent {
        let glow_rect = Rect::from_min_max(rect.min, pos2(rect.right(), (rect.top() + 26.0).min(rect.bottom())));
        let mut glow = egui::Mesh::default();
        glow.colored_vertex(glow_rect.left_top(), c.gamma_multiply(0.14));
        glow.colored_vertex(glow_rect.right_top(), c.gamma_multiply(0.14));
        glow.colored_vertex(glow_rect.left_bottom(), Color32::TRANSPARENT);
        glow.colored_vertex(glow_rect.right_bottom(), Color32::TRANSPARENT);
        glow.add_triangle(0, 1, 2);
        glow.add_triangle(1, 3, 2);
        bg_shapes.push(egui::Shape::mesh(glow));
    }

    bg_shapes.push(egui::Shape::rect_stroke(
        rect,
        3.0_f32,
        Stroke::new(1.0_f32, EDGE),
        egui::StrokeKind::Inside,
    ));
    bg_shapes.push(egui::Shape::line_segment(
        [pos2(rect.left() + 2.0, rect.top() + 1.0), pos2(rect.right() - 2.0, rect.top() + 1.0)],
        Stroke::new(1.0_f32, accent.map_or(SPECULAR, |c| c.gamma_multiply(0.85))),
    ));
    p.set(bg_idx, egui::Shape::Vec(bg_shapes));
    inner
}

fn panel<R>(ui: &mut Ui, title: &str, accent: Option<Color32>, add: impl FnOnce(&mut Ui) -> R) -> R {
    glass_panel(
        ui,
        accent,
        |ui| {
            ui.horizontal(|ui| {
                if let Some(c) = accent {
                    let (dot, _) = ui.allocate_exact_size(vec2(6.0, 10.0), Sense::hover());
                    ui.painter().circle_filled(dot.center(), 2.5, c);
                }
                ui.label(RichText::new(title).size(10.0).strong().color(DIM));
            });
        },
        add,
    )
}

/// A module card: glowing accent header, hover explanation, and bypass pill.
fn module<R>(
    ui: &mut Ui,
    title: &str,
    tip: &str,
    accent: Color32,
    bypass: &BoolParam,
    setter: &ParamSetter<'_>,
    add: impl FnOnce(&mut Ui) -> R,
) -> R {
    let bypassed = bypass.value();
    let card_accent = if bypassed { DIM.gamma_multiply(0.45) } else { accent };
    let head = |ui: &mut Ui| {
        ui.horizontal(|ui| {
            let (dot, _) = ui.allocate_exact_size(vec2(7.0, 12.0), Sense::hover());
            let p = ui.painter();
            if !bypassed {
                p.circle_filled(dot.center(), 4.5, accent.gamma_multiply(0.25));
                p.circle_filled(dot.center(), 2.5, accent);
            } else {
                p.circle_stroke(dot.center(), 2.5, Stroke::new(1.0_f32, DIM));
            }
            ui.label(
                RichText::new(title)
                    .size(10.5)
                    .strong()
                    .color(if bypassed { DIM } else { TEXT }),
            )
            .on_hover_text(tip);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                param_pill(ui, "BYP", bypass, CRIMSON, setter);
            });
        });
    };
    glass_panel(ui, Some(card_accent), head, add)
}

/// Illuminated glass control. `Some(active)` draws a toggle LED, `None` is a one-shot button.
fn neon_control(
    ui: &mut Ui,
    label: &str,
    active: Option<bool>,
    enabled: bool,
    accent: Color32,
    height: f32,
) -> egui::Response {
    let font = FontId::proportional(10.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font, TEXT);
    let led = active.is_some();
    let w = galley.size().x + if led { 22.0 } else { 18.0 };
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(vec2(w, height), sense);
    let p = ui.painter();
    let hovered = enabled && resp.hovered();
    let on = active.unwrap_or(false);

    let (fill, border) = match active {
        Some(on) if on => (
            accent.gamma_multiply(if hovered { 0.24 } else { 0.16 }),
            accent.gamma_multiply(0.85),
        ),
        Some(_) if hovered => (PANEL_TOP, SPECULAR),
        Some(_) => (WELL, EDGE),
        None if enabled => (
            accent.gamma_multiply(if hovered { 0.30 } else { 0.20 }),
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
        rect.left() + 14.0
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

fn neon_pill(
    ui: &mut Ui,
    label: &str,
    active: bool,
    accent: Color32,
    height: f32,
) -> egui::Response {
    neon_control(ui, label, Some(active), true, accent, height)
}

fn param_pill(
    ui: &mut Ui,
    label: &str,
    param: &BoolParam,
    accent: Color32,
    setter: &ParamSetter<'_>,
) {
    let value = param.value();
    if neon_pill(ui, label, value, accent, 18.0).clicked() {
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
    height: f32,
) -> egui::Response {
    neon_control(ui, label, None, enabled, accent, height)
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

fn spectrum_color(t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.45 {
        VIOLET.lerp_to_gamma(CYAN, t / 0.45)
    } else if t < 0.82 {
        CYAN.lerp_to_gamma(Color32::from_rgb(0x9a, 0xf8, 0xff), (t - 0.45) / 0.37)
    } else {
        Color32::from_rgb(0x9a, 0xf8, 0xff).lerp_to_gamma(MAGENTA, (t - 0.82) / 0.18 * 0.65)
    }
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

/// Multi-stop luminous spectrum fill from `base_y` up to `points`.
fn spectrum_fill(points: &[Pos2], base_y: f32, height: f32) -> egui::Shape {
    let mut mesh = egui::Mesh::default();
    let floor_col = VIOLET.gamma_multiply(0.03);
    for pt in points {
        let shade = ((base_y - pt.y).max(0.0) / height).clamp(0.0, 1.0);
        let top_col = spectrum_color(shade).gamma_multiply(0.18 + 0.50 * shade);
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

/// Shared single-gesture drag, Shift fine-tune and double-click reset for knobs and sliders.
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
    let col_w = diameter.max(36.0);
    ui.allocate_ui_with_layout(vec2(col_w, diameter + 30.0), egui::Layout::top_down(egui::Align::Center), |ui| {
        ui.set_width(col_w);
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.label(RichText::new(label).size(9.5).strong().color(DIM));

        let (rect, resp) = ui.allocate_exact_size(vec2(diameter, diameter), Sense::click_and_drag());
        let resp = resp.on_hover_cursor(egui::CursorIcon::ResizeVertical);
        drag_param(ui, &resp, id_salt, param, -resp.drag_delta().y, 140.0, setter);

        let norm = param.unmodulated_normalized_value().clamp(0.0, 1.0);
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

        if let Some(ai) = ai_plain {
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
                .size(10.0)
                .color(if hovered { TEXT } else if dimmed { DIM } else { active_col }),
        );
        rect
    }).inner
}

/// Sleek glowing horizontal slider with embedded monospace readout.
fn neon_slider(
    ui: &mut Ui,
    id_salt: &str,
    param: &FloatParam,
    accent: Color32,
    width: f32,
    setter: &ParamSetter<'_>,
) -> Rect {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 18.0), Sense::click_and_drag());
    let resp = resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
    drag_param(ui, &resp, id_salt, param, resp.drag_delta().x, width, setter);

    // A click without movement never triggers drag_param, so jump to the pointer here.
    if resp.clicked() && !resp.double_clicked() && !resp.drag_stopped() {
        let x = resp.interact_pointer_pos().map_or(rect.left(), |p| p.x);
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
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        param.normalized_value_to_string(norm, true),
        FontId::monospace(10.0),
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

/// Magnitude of the chain's three-band biquad EQ at `f`.
fn eq_db(f: f32, low_db: f32, mid_db: f32, high_db: f32, sample_rate: f32) -> f32 {
    neural_master_dsp::eq_response_db(f, low_db, mid_db, high_db, sample_rate)
}

fn eq_display(
    ui: &mut Ui,
    p: &NeuralMasterParams,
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
    let font = FontId::proportional(9.5);
    let mono = FontId::monospace(9.0);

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
        wake.colored_vertex(*pk, CYAN.gamma_multiply(0.09));
        wake.colored_vertex(*sp, Color32::TRANSPARENT);
    }
    painter.add(strip_mesh(wake));

    glow_line(
        &painter,
        &spec_pts,
        1.5,
        VIOLET.lerp_to_gamma(CYAN, 0.5),
        Color32::from_rgb(0x9a, 0xf6, 0xff),
    );
    painter.add(egui::Shape::line(
        peak_pts,
        Stroke::new(1.0_f32, CYAN.gamma_multiply(0.45)),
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
            painter.circle_filled(pt, 5.0, MAGENTA.gamma_multiply(0.28));
            painter.circle_filled(pt, 2.2, TEXT);
            let f_txt = if pf >= 1000.0 {
                format!("{:.2}k", pf / 1000.0)
            } else {
                format!("{pf:.0}")
            };
            hud_badge(
                pos2(rect.right() - 28.0, rect.top() + 17.0),
                format!("PEAK {f_txt} Hz  {peak_db:.1} dB"),
                MAGENTA,
                MAGENTA.lerp_to_gamma(TEXT, 0.4),
            );
        }
    }

    let bands = [
        ("LOW", &t.low, 20.0, 200.0, CYAN),
        ("MID", &t.mid, 200.0, 4000.0, VIOLET),
        ("HIGH", &t.high, 4000.0, 20_000.0, EMERALD),
    ];
    for (name, field, f0, f1, col) in bands {
        let v = load(field).clamp(0.0, 1.0);
        let top = rect.bottom() - v * rect.height() * 0.28;
        let bar = Rect::from_min_max(pos2(x(f0) + 1.0, top), pos2(x(f1) - 1.0, rect.bottom()));
        vgrad_rect(&painter, bar, col.gamma_multiply(0.14), col.gamma_multiply(0.02));
        painter.line_segment(
            [pos2(bar.left(), bar.top()), pos2(bar.right(), bar.top())],
            Stroke::new(1.5_f32, col.gamma_multiply(0.65)),
        );
        painter.text(
            pos2(bar.center().x, rect.bottom() - 4.0),
            Align2::CENTER_BOTTOM,
            format!("{name} {:.0}%", v * 100.0),
            font.clone(),
            col.lerp_to_gamma(TEXT, 0.4),
        );
    }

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
        painter.text(
            pos2(x(f) + 3.0, rect.top() + 3.0),
            Align2::LEFT_TOP,
            label,
            mono.clone(),
            DIM,
        );
    }
    for db in [-40.0, -60.0, -80.0_f32] {
        painter.text(
            pos2(rect.left() + 4.0, sy(db) - 1.0),
            Align2::LEFT_BOTTOM,
            format!("{db:.0}"),
            mono.clone(),
            VIOLET.lerp_to_gamma(CYAN, 0.5).gamma_multiply(0.8),
        );
    }
    for db in [-12.0, -6.0, 0.0, 6.0, 12.0_f32] {
        painter.text(
            pos2(rect.right() - 4.0, y(db) - 1.0),
            Align2::RIGHT_BOTTOM,
            format!("{db:+.0}"),
            mono.clone(),
            CYAN.gamma_multiply(0.75),
        );
    }

    let manual = [p.low_db.value(), p.mid_db.value(), p.high_db.value()];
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
    let curve = |g: [f32; 3], b: &[f32; N_BANDS]| -> Vec<Pos2> {
        (0..POINTS)
            .map(|i| {
                let f = 20.0 * 1000f32.powf(i as f32 / (POINTS - 1) as f32);
                pos2(
                    x(f),
                    y((eq_db(f, g[0], g[1], g[2], sample_rate)
                        + bands_response_db(f, b, sample_rate))
                    .clamp(-DB_RANGE, DB_RANGE)),
                )
            })
            .collect()
    };

    let applied_pts = curve(manual, &bands);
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
        let curve_pts = curve([0.0; 3], &bands);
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

    let nodes = [
        ("LOW", &p.low_db, 60.0),
        ("MID", &p.mid_db, 900.0),
        ("HIGH", &p.high_db, 8_000.0),
    ];
    for (i, (band_name, param, f)) in nodes.into_iter().enumerate() {
        let center = pos2(x(f), y(param.value().clamp(-DB_RANGE, DB_RANGE)));
        let resp = ui
            .interact(
                Rect::from_center_size(center, vec2(20.0, 20.0)),
                egui::Id::unique(("eq-node", i)),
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
        if active {
            painter.line_segment(
                [center, pos2(center.x, y(0.0))],
                Stroke::new(1.0_f32, CYAN.gamma_multiply(0.5)),
            );
        }
        painter.circle_filled(center, if active { 11.0 } else { 8.0 }, CYAN.gamma_multiply(0.22));
        painter.circle(
            center,
            if active { 6.5 } else { 5.0 },
            WELL,
            Stroke::new(2.0_f32, if active { TEXT } else { CYAN }),
        );
        painter.circle_filled(center, 2.0, if active { TEXT } else { CYAN });
        if active {
            let badge_pos = pos2(center.x, center.y - 14.0);
            painter.text(
                badge_pos,
                Align2::CENTER_BOTTOM,
                format!("{band_name} {:+.1} dB", param.value()),
                mono.clone(),
                TEXT,
            );
        }
    }

    if let Some(hover) = canvas_resp.hover_pos() {
        if rect.contains(hover) {
            let cross_col = CYAN.gamma_multiply(0.28);
            painter.line_segment([pos2(hover.x, rect.top()), pos2(hover.x, rect.bottom())], Stroke::new(1.0_f32, cross_col));
            painter.line_segment([pos2(rect.left(), hover.y), pos2(rect.right(), hover.y)], Stroke::new(1.0_f32, cross_col));
            let hf = inv_x(hover.x);
            let spec_db_at = SPEC_CEIL_DB - ((hover.y - rect.top()) / rect.height()) * (SPEC_CEIL_DB - SPEC_FLOOR_DB);
            let eq_at = eq_db(hf, manual[0], manual[1], manual[2], sample_rate)
                + bands_response_db(hf, &bands, sample_rate);
            let f_label = if hf >= 1000.0 {
                format!("{:.2} kHz", hf / 1000.0)
            } else {
                format!("{hf:.0} Hz")
            };
            hud_badge(
                pos2(rect.right() - 28.0, rect.top() + 36.0),
                format!("{f_label}   {spec_db_at:.1} dBFS   EQ {eq_at:+.1} dB"),
                CYAN,
                TEXT,
            );
        }
    }

    let legend = painter.text(
        pos2(rect.left() + 28.0, rect.top() + 18.0),
        Align2::LEFT_TOP,
        if eq_bypassed { "○ EQ BYPASSED" } else { "● APPLIED EQ" },
        font.clone(),
        if eq_bypassed { DIM } else { CYAN },
    );
    painter.text(
        pos2(legend.right() + 10.0, legend.top()),
        Align2::LEFT_TOP,
        "┅ TONE TARGET",
        font,
        AMBER,
    );

    let delta = |f: f32| bands_response_db(f, &bands, sample_rate);
    ui.label(small(
        format!(
            "TONE DELTA 100 Hz {:+.1}   1 kHz {:+.1}   10 kHz {:+.1} dB     SPECTRUM dBFS (L) · EQ dB (R)",
            delta(100.0),
            delta(1000.0),
            delta(10_000.0)
        ),
        DIM,
    ));
}

/// Copies the model's glue/width/gain staging into the manual controls and zeroes strength. The
/// EQ knobs are left alone: tone is the fitted ten-band curve, which keeps following the
/// measurement, so there is nothing to bake into three knobs.
fn apply_ai(p: &NeuralMasterParams, t: &Telemetry, setter: &ParamSetter<'_>) {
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
}

const FACTORY_PRESETS: [FactoryPreset; 3] = [
    FactoryPreset {
        name: "STREAM",
        target_lufs: -14.0,
        ceiling_db: -1.0,
        ai_strength: 0.8,
        glue: 0.35,
        width: 1.0,
    },
    FactoryPreset {
        name: "CLUB",
        target_lufs: -9.0,
        ceiling_db: -0.3,
        ai_strength: 0.85,
        glue: 0.6,
        width: 1.15,
    },
    FactoryPreset {
        name: "GENTLE",
        target_lufs: -16.0,
        ceiling_db: -1.5,
        ai_strength: 0.5,
        glue: 0.1,
        width: 1.0,
    },
];

fn apply_preset(p: &NeuralMasterParams, preset: &FactoryPreset, setter: &ParamSetter<'_>) {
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
    if !(1..=2).contains(&channels) || sample_rate == 0 {
        return Err(format!("unsupported channel count {channels}"));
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
    if analyzer.snapshot().loudness_db <= -39.5 {
        return Err("reference is silent or below the analyzer floor".into());
    }
    Ok(tone.integrated().db)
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
    p: &NeuralMasterParams,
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

fn meter_column(
    ui: &mut Ui,
    label: &str,
    value: String,
    value_color: Color32,
    clip_lit: Option<bool>,
    paint: impl FnOnce(&egui::Painter, Rect),
) {
    ui.vertical(|ui| {
        ui.set_width(42.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(RichText::new(label).size(9.5).strong().color(DIM));
            if let Some(lit) = clip_lit {
                let (led, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                let p = ui.painter();
                if lit {
                    p.circle_filled(led.center(), 4.5, CRIMSON.gamma_multiply(0.35));
                    p.circle_filled(led.center(), 2.5, CRIMSON);
                } else {
                    p.circle_filled(led.center(), 2.0, EDGE);
                }
            }
        });
        let (rect, _) = ui.allocate_exact_size(vec2(42.0, METER_H), Sense::hover());
        let bar = Rect::from_min_size(rect.min, vec2(18.0, METER_H));
        let painter = ui.painter_at(rect);
        painter.rect_filled(bar.expand(1.0), 2.0_f32, WELL);
        painter.rect_stroke(bar.expand(1.0), 2.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);
        paint(&painter, bar);
        ui.label(RichText::new(value).monospace().size(10.0).color(value_color));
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
        FontId::monospace(8.0),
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
    let value_color = if hold > -0.5 { CRIMSON } else { TEXT };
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

fn history_graph(ui: &mut Ui, p: &NeuralMasterParams, t: &Telemetry) {
    const TOP_LUFS: f32 = -6.0;
    const BOTTOM_LUFS: f32 = -36.0;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), HIST_H), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0_f32, WELL);
    painter.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);

    let y = |lufs: f32| {
        let frac = (TOP_LUFS - lufs.clamp(BOTTOM_LUFS, TOP_LUFS)) / (TOP_LUFS - BOTTOM_LUFS);
        rect.top() + frac * rect.height()
    };
    let x = |i: usize| rect.left() + i as f32 / (HIST_LEN - 1) as f32 * rect.width();
    let mono = FontId::monospace(9.0);
    for lufs in [-12.0, -18.0, -24.0, -30.0_f32] {
        painter.line_segment(
            [pos2(rect.left(), y(lufs)), pos2(rect.right(), y(lufs))],
            Stroke::new(1.0_f32, EDGE.gamma_multiply(0.6)),
        );
        if lufs % 12.0 == 0.0 {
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
    let mut right = rect.right() - 6.0;
    let font = FontId::proportional(9.5);
    for (text, color) in [("TARGET", AMBER), ("OUT (PRE-MATCH)", CYAN), ("IN", DIM)] {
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

/// Recessed OLED metric readout tile in the I/O rail.
fn oled_metric(ui: &mut Ui, label: &str, value: String, color: Color32, alert: Option<Color32>) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 32.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 3.0_f32, WELL);
    let border = alert.unwrap_or(EDGE);
    p.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    p.text(
        pos2(rect.left() + 6.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(8.5),
        alert.unwrap_or(DIM),
    );
    p.text(
        pos2(rect.left() + 6.0, rect.bottom() - 3.0),
        Align2::LEFT_BOTTOM,
        value,
        FontId::monospace(12.0),
        color,
    );
    resp
}

fn rail(
    ui: &mut Ui,
    p: &NeuralMasterParams,
    t: &Telemetry,
    m: &Meters,
    setter: &ParamSetter<'_>,
) {
    let tp_db = amp_db(load(&t.true_peak));
    let over = tp_db > p.ceiling_db.value() + 0.1;

    panel(ui, "I/O METERING", Some(EMERALD), |ui| {
        ui.set_width(RAIL_W - 20.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            level_meter(ui, "IN", m.level[0], m.hold[0]);
            level_meter(ui, "OUT", m.level[1], m.hold[1]);
            gr_meter(ui, m.gr);
        });
        ui.add_space(5.0);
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
            format!("{tp_db:.1} dBTP"),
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

    ui.add_space(4.0);
    panel(ui, "DELIVERY", Some(VIOLET), |ui| {
        ui.set_width(RAIL_W - 20.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            for preset in &FACTORY_PRESETS {
                let hint = format!(
                    "{:.0} LUFS · {:.1} dBTP ceiling · glue {:.0}% · width {:.2}x",
                    preset.target_lufs,
                    preset.ceiling_db,
                    preset.glue * 100.0,
                    preset.width
                );
                if neon_button(ui, preset.name, false, VIOLET, 17.0)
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
    ui.spacing_mut().item_spacing.y = 3.0;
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
            if neon_button(ui, "RESET", true, AMBER, 15.0).clicked() {
                t.mix_reset.store(true, Ordering::Relaxed);
            }
        });
    });
    for (head, short, advice, color) in findings {
        ui.horizontal(|ui| {
            let (dot, _) = ui.allocate_exact_size(vec2(6.0, 10.0), Sense::hover());
            ui.painter().circle_filled(dot.center(), 2.5, color);
            ui.label(RichText::new(head).monospace().size(10.0).color(color));
            ui.label(small(short, DIM));
        })
        .response
        .on_hover_text(advice);
    }
}

/// Flux-style luminous goniometer & phase correlation display.
fn vectorscope_display(ui: &mut Ui, scope: &Vectorscope) {
    let (rect, _) = ui.allocate_exact_size(vec2(ANALYZER_H, ANALYZER_H), Sense::hover());
    let painter = ui.painter_at(rect);
    vgrad_rect(&painter, rect, Color32::from_rgb(0x07, 0x0a, 0x10), WELL);
    painter.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, EDGE), egui::StrokeKind::Inside);
    let font = FontId::monospace(8.5);

    let bar_h = 30.0;
    let plot = Rect::from_min_max(rect.min, pos2(rect.right(), rect.bottom() - bar_h));
    let radius = plot.width().min(plot.height()) * 0.5 - 15.0;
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
            EMERALD.lerp_to_gamma(DIM, 0.55),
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
        FontId::proportional(9.5),
        DIM,
    );
    painter.text(
        pos2(rect.right() - 6.0, rect.top() + 4.0),
        Align2::RIGHT_TOP,
        format!("AGC {:+.0} dB", 20.0 * scope.gain.log10()),
        font.clone(),
        CYAN.lerp_to_gamma(DIM, 0.4),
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
    accent: Color32,
    global_bypass: bool,
    bypass_param: Option<&BoolParam>,
    setter: &ParamSetter<'_>,
) {
    let mod_bypassed = bypass_param.is_some_and(|b| b.value());
    let active = !global_bypass && !mod_bypassed;
    let sense = if bypass_param.is_some() { Sense::click() } else { Sense::hover() };
    let font = FontId::monospace(9.5);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font, TEXT);
    let (rect, resp) = ui.allocate_exact_size(vec2(galley.size().x + 12.0, 18.0), sense);
    let p = ui.painter();
    let fill = if active {
        accent.gamma_multiply(if resp.hovered() { 0.25 } else { 0.14 })
    } else {
        WELL
    };
    let border = if active {
        accent.gamma_multiply(0.8)
    } else {
        EDGE
    };
    p.rect_filled(rect, 3.0_f32, fill);
    p.rect_stroke(rect, 3.0_f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    p.galley(
        pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5),
        galley,
        if active { TEXT } else { DIM },
    );
    if let (Some(param), true) = (bypass_param, resp.clicked()) {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, !param.value());
        setter.end_set_parameter(param);
    }
}

/// Compact AI telemetry badge with a tiny centered magnitude bar.
fn ai_chip(ui: &mut Ui, width: f32, label: &str, value: String, norm: f32, active: bool) {
    let (rect, _) = ui.allocate_exact_size(vec2(width.max(40.0), 26.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 2.5_f32, WELL);
    p.rect_stroke(
        rect,
        2.5_f32,
        Stroke::new(1.0_f32, if active { AMBER.gamma_multiply(0.35) } else { EDGE }),
        egui::StrokeKind::Inside,
    );
    p.text(
        pos2(rect.left() + 5.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(8.5),
        DIM,
    );
    p.text(
        pos2(rect.right() - 5.0, rect.top() + 3.0),
        Align2::RIGHT_TOP,
        value,
        FontId::monospace(9.5),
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
    p: &NeuralMasterParams,
    t: &Telemetry,
    reference: &ReferenceTarget,
    setter: &ParamSetter<'_>,
    spec: &Spectrum,
    spec_in: &Spectrum,
    scope: &Vectorscope,
    meters: &Meters,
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
        let (badge, _) = ui.allocate_exact_size(vec2(10.0, 20.0), Sense::hover());
        let bp = ui.painter();
        let bc = if global_byp { CRIMSON } else { CYAN };
        bp.circle_filled(badge.center(), 6.0, bc.gamma_multiply(0.28));
        bp.circle_filled(badge.center(), 3.2, bc);

        ui.label(RichText::new("NEURAL MASTER").size(16.0).strong().color(TEXT));
        ui.add_space(4.0);
        ui.spacing_mut().item_spacing.x = 3.0;
        flow_node(ui, "EQ", CYAN, global_byp, Some(&p.bypass_eq), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "DYN", VIOLET, global_byp, Some(&p.bypass_dyn), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "IMG", EMERALD, global_byp, Some(&p.bypass_img), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "MAX", AMBER, global_byp, Some(&p.bypass_max), setter);
        ui.label(small("›", DIM));
        flow_node(ui, "TP LIM", MAGENTA, global_byp, None, setter);

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            param_pill(ui, "BYPASS", &p.bypass, CRIMSON, setter);
            param_pill(ui, "ASSISTANT", &p.ai_assist, AMBER, setter);
            param_pill(ui, "REF", &p.ref_match, MAGENTA, setter);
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
                tone_sparkline(ui, &bands, live.as_ref(), MAGENTA).on_hover_text(format!(
                    "Target curve from {source}:\n{}\n\nThe bright line is the input right now.",
                    band_summary(&bands)
                ));
                if ui.small_button("×").on_hover_text("Clear reference").clicked() {
                    reference.clear();
                    if let Ok(mut saved) = p.reference.lock() {
                        saved.clear();
                    }
                    ui.ctx()
                        .data_mut(|d| d.remove::<String>(egui::Id::unique(REF_STATUS_ID)));
                }
            } else if ref_status.is_empty() && p.ref_match.value() {
                tone_sparkline(ui, &DEFAULT_TARGET_DB, live.as_ref(), MAGENTA).on_hover_text(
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
            ui.label(small("MLP 11-24-24-4", DIM));
        });
    });
    ui.add_space(8.0);

    ui.horizontal_top(|ui| {
        let main_w = (ui.available_width() - RAIL_W - ui.spacing().item_spacing.x).max(240.0);
        ui.vertical(|ui| {
            ui.set_width(main_w);
            ui.horizontal_top(|ui| {
                let eq_w = (ui.available_width() - ANALYZER_H - ui.spacing().item_spacing.x).max(120.0);
                ui.vertical(|ui| {
                    ui.set_width(eq_w);
                    eq_display(ui, p, t, setter, spec, spec_in);
                });
                vectorscope_display(ui, scope);
            });
            ui.add_space(6.0);

            panel(ui, "MASTER ASSISTANT · 200 ms INFERENCE", Some(if ai_on { AMBER } else { DIM }), |ui| {
                ui.horizontal(|ui| {
                    ui.label(small("STRENGTH", DIM));
                    neon_slider(ui, "ai-strength", &p.ai_strength, CYAN, 94.0, setter);
                    ui.add_space(8.0);
                    ui.label(small("TARGET", DIM));
                    neon_slider(ui, "target-lufs", &p.target_lufs, AMBER, 94.0, setter);
                    ui.add_space(8.0);
                    if neon_button(ui, "APPLY AI", ai_on, CYAN, 19.0).clicked() {
                        apply_ai(p, t, setter);
                    }
                    ui.add_space(6.0);
                    param_pill(ui, "HOLD", &p.ai_hold, EMERALD, setter);
                    let progress = load(&t.learn_progress);
                    let (status, status_col) = if progress < 0.0 {
                        ("FOLLOWING".to_string(), DIM)
                    } else if progress < 1.0 {
                        (format!("LEARN {:.0}%", progress * 100.0), EMERALD)
                    } else {
                        ("HELD".to_string(), EMERALD)
                    };
                    ui.label(RichText::new(status).monospace().size(10.0).color(status_col))
                        .on_hover_text("HOLD learns from 10 s of the loudest non-silent passage, sets the suggestion once and keeps it. A section 6 dB louder for 600 ms restarts the window. Off: follows the music every 200 ms.");
                });
                ui.add_space(3.0);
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
            ui.add_space(6.0);

            let ai_opt = |v: f32| ai_on.then_some(v);
            ui.columns(4, |cols| {
                module(
                    &mut cols[0],
                    "EQUALIZER",
                    "Three bands split at 200 Hz and 4 kHz; drag curve nodes or turn knobs. DYN cuts 2, 4 and 8 kHz briefly when a moment is harsher than real masters get.",
                    CYAN,
                    &p.bypass_eq,
                    setter,
                    |ui| {
                        ui.set_min_height(MODULE_H);
                        let byp = p.bypass_eq.value();
                        ui.add_space(8.0);
                        ui.columns(4, |kcols| {
                            kcols[0].vertical_centered(|ui| {
                                rotary_knob(ui, "k-low", "LOW", &p.low_db, None, CYAN, true, 0.0, 36.0, byp, setter);
                            });
                            kcols[1].vertical_centered(|ui| {
                                rotary_knob(ui, "k-mid", "MID", &p.mid_db, None, CYAN, true, 0.0, 36.0, byp, setter);
                            });
                            kcols[2].vertical_centered(|ui| {
                                rotary_knob(ui, "k-high", "HIGH", &p.high_db, None, CYAN, true, 0.0, 36.0, byp, setter);
                            });
                            kcols[3].vertical_centered(|ui| {
                                rotary_knob(ui, "k-dyn", "DYN", &p.dyn_tone, None, CYAN, false, 0.0, 36.0, byp, setter);
                            });
                        });
                    },
                );
                module(
                    &mut cols[1],
                    "DYNAMICS",
                    "Input drive, a three-band compressor (split at 150 Hz and 3 kHz) and the RMS glue compressor.",
                    VIOLET,
                    &p.bypass_dyn,
                    setter,
                    |ui| {
                        ui.set_min_height(MODULE_H);
                        let byp = p.bypass_dyn.value();
                        ui.add_space(6.0);
                        ui.columns(3, |kcols| {
                            kcols[0].vertical_centered(|ui| {
                                rotary_knob(ui, "k-in", "INPUT", &p.input_db, ai_opt(load(&t.ai_input)), VIOLET, true, 0.0, 44.0, byp, setter);
                            });
                            kcols[1].vertical_centered(|ui| {
                                rotary_knob(ui, "k-mb", "MULTI", &p.mb_amount, None, VIOLET, false, 0.0, 44.0, byp, setter);
                            });
                            kcols[2].vertical_centered(|ui| {
                                rotary_knob(ui, "k-glue", "GLUE", &p.glue, ai_opt(load(&t.ai_glue)), VIOLET, false, 0.0, 44.0, byp, setter);
                            });
                        });
                    },
                );
                module(
                    &mut cols[2],
                    "IMAGER",
                    "Stereo width: 0 is mono, 1 leaves the image alone, 2 doubles side energy.",
                    EMERALD,
                    &p.bypass_img,
                    setter,
                    |ui| {
                        ui.set_min_height(MODULE_H);
                        let byp = p.bypass_img.value();
                        ui.vertical_centered(|ui| {
                            rotary_knob(ui, "k-width", "WIDTH", &p.width, ai_opt(load(&t.ai_width)), EMERALD, true, 1.0, 56.0, byp, setter);
                            let corr = scope.correlation;
                            let (badge, bcol) = if corr < 0.0 {
                                ("PHASE RISK", CRIMSON)
                            } else if p.width.value() > 1.25 {
                                ("WIDE FIELD", EMERALD)
                            } else if p.width.value() < 0.5 {
                                ("NARROW / MONO", YELLOW)
                            } else {
                                ("BALANCED", EMERALD)
                            };
                            ui.label(RichText::new(badge).monospace().size(9.0).color(if byp { DIM } else { bcol }));
                        });
                    },
                );
                module(
                    &mut cols[3],
                    "MAXIMIZER",
                    "Output gain, a soft clipper that shaves peaks before the limiter, and the true-peak lookahead limiter's ceiling.",
                    AMBER,
                    &p.bypass_max,
                    setter,
                    |ui| {
                        ui.set_min_height(MODULE_H);
                        let byp = p.bypass_max.value();
                        ui.add_space(6.0);
                        ui.columns(3, |kcols| {
                            kcols[0].vertical_centered(|ui| {
                                rotary_knob(ui, "k-ceil", "CEILING", &p.ceiling_db, None, AMBER, false, 0.0, 44.0, byp, setter);
                            });
                            kcols[1].vertical_centered(|ui| {
                                rotary_knob(ui, "k-clip", "CLIP", &p.clip, ai_opt(load(&t.ai_clip)), AMBER, false, 0.0, 44.0, byp, setter);
                            });
                            kcols[2].vertical_centered(|ui| {
                                rotary_knob(ui, "k-out", "OUTPUT", &p.output_db, ai_opt(load(&t.ai_output)), AMBER, true, 0.0, 44.0, byp, setter);
                            });
                        });
                    },
                );
            });
            ui.add_space(6.0);

            ui.columns(2, |cols| {
                panel(&mut cols[0], "SHORT-TERM LOUDNESS · 30 s HISTORY†", Some(CYAN), |ui| {
                    history_graph(ui, p, t)
                });
                panel(&mut cols[1], "MIX CHECK", Some(AMBER), |ui| mix_check(ui, t));
            });
        });
        ui.vertical(|ui| rail(ui, p, t, meters, setter));
    });

    ui.add_space(3.0);
    ui.label(small(
        "* BS.1770-style K-weighted gated loudness (not certified R128).  ** 4x Lanczos true-peak estimate; 2.5 ms latency reported to host.",
        DIM,
    ));
    ui.label(small(
        "† ~3 s ungated K-weighted average. Gain match attenuates the louder path without boosting. Weights distilled from a synthetic teacher.",
        DIM,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records the host calls the editor makes: `(kind, param, normalized value)`.
    #[derive(Default)]
    struct StubGui {
        log: std::sync::Mutex<Vec<(&'static str, ParamPtr, f32)>>,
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

    fn demo_telemetry() -> Telemetry {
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

    fn content_rect(p: &NeuralMasterParams, t: &Telemetry, spec: &Spectrum, spec_in: &Spectrum, scope: &Vectorscope) -> Rect {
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
            let mut out = ctx.run_ui(input, |ui| content = frame(ui, p, t, &ReferenceTarget::default(), &setter, spec, spec_in, scope, &Meters::new()));
            out.textures_delta.clear();
        }
        content
    }

    #[test]
    fn eq_curve_matches_band_gains() {
        for f in [20.0, 200.0, 1000.0, 4000.0, 20_000.0] {
            assert!(eq_db(f, 0.0, 0.0, 0.0, 48_000.0).abs() < 1e-3, "unity at {f}");
        }
        assert!((eq_db(1.0, 6.0, 0.0, -3.0, 48_000.0) - 6.0).abs() < 0.05);
        assert!((eq_db(1.0e6, 6.0, 0.0, -3.0, 48_000.0) + 3.0).abs() < 0.05);
    }

    #[test]
    fn layout_fits_the_window() {
        let p = NeuralMasterParams::default();
        let (w, h) = SIZE;
        let content = content_rect(&p, &demo_telemetry(), &Spectrum::new(), &Spectrum::new(), &Vectorscope::new());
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
                frame(ui, &p, &t, &ReferenceTarget::default(), &setter, &spec, &Spectrum::new(), &scope, &Meters::new());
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
        let up = |px: f32| pos2(node.x, node.y - px);
        step(vec![egui::Event::PointerMoved(node), button(node, true)]);
        step(vec![egui::Event::PointerMoved(up(20.0))]);
        step(vec![egui::Event::PointerMoved(up(40.0))]);
        step(vec![button(up(40.0), false)]);

        let log = gui_inner.log.lock().unwrap();
        let low = p.low_db.as_ptr();
        let kinds: Vec<_> = log.iter().filter(|c| c.1 == low).map(|c| c.0).collect();
        assert_eq!(kinds.first(), Some(&"begin"), "{kinds:?}");
        assert_eq!(kinds.last(), Some(&"end"), "{kinds:?}");
        assert_eq!(kinds.iter().filter(|k| **k == "begin").count(), 1);
        assert!(
            log.iter().all(|c| c.1 == low),
            "only the low band may change"
        );
        let last = log.iter().rev().find(|c| c.0 == "set").unwrap().2;
        assert!(
            (last - (40.0 / (ANALYZER_H * 0.5) * 15.0 + 12.0) / 24.0).abs() < 0.01,
            "{last}"
        );
    }

    #[test]
    fn dragging_a_rotary_knob_sets_one_gesture() {
        let p = NeuralMasterParams::default();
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
                    knob_rect = rotary_knob(ui, "test-glue", "GLUE", &p.glue, None, VIOLET, false, 0.0, 52.0, false, &setter);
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

        let log = gui_inner.log.lock().unwrap();
        let glue = p.glue.as_ptr();
        let kinds: Vec<_> = log.iter().filter(|c| c.1 == glue).map(|c| c.0).collect();
        assert_eq!(kinds.first(), Some(&"begin"), "{kinds:?}");
        assert_eq!(kinds.last(), Some(&"end"), "{kinds:?}");
        assert_eq!(kinds.iter().filter(|k| **k == "begin").count(), 1);
        let last = log.iter().rev().find(|c| c.0 == "set").unwrap().2;
        assert!((last - 35.0 / 140.0).abs() < 0.02, "{last}");
    }

    #[test]
    fn double_clicking_rotary_knob_resets_and_dragging_slider_sets_one_gesture() {
        let p = NeuralMasterParams::default();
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
        let p = NeuralMasterParams::default();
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
        let p = NeuralMasterParams::default();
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
        let p = NeuralMasterParams::default();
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
        // Presets must not touch what the model or the user already decided.
        assert_eq!(value_of(p.input_db.as_ptr()), None);
        assert_eq!(value_of(p.low_db.as_ptr()), None);
        assert_eq!(value_of(p.output_db.as_ptr()), None);
    }

    #[test]
    fn reference_reader_accepts_float_wav() {
        let path = std::env::temp_dir().join("neural-master-ref-test.wav");
        let frames = [[0.5f32, -0.5], [0.25, -0.25]];
        write_float_wav(&path, &frames, 48_000);
        let wav = read_reference_wav(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(wav.sample_rate, 48_000.0);
        assert_eq!(wav.frames, frames);
    }

    #[test]
    fn reference_analysis_measures_a_ten_band_curve() {
        let path = std::env::temp_dir().join("neural-master-ref-tone.wav");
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
        b.extend_from_slice(&(sample_rate * 8).to_le_bytes());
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
