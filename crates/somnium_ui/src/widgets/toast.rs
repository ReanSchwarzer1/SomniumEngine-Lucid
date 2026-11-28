//! Transient status toasts (Phase 26-I). Hit-test is off — they never steal clicks.

use crate::{
    draw::DrawingContext,
    message::UiMessage,
    node::{Control, LayoutCtx, UiNode},
    theme,
    types::Rect,
    widget::{Widget, WidgetBuilder},
};
use glam::Vec2;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum ToastMessage {
    Push(String),
    /// CONTROL-I: an error toast, which does **not** expire.
    ///
    /// A four-second failure notice is a failure notice you miss while looking
    /// at the thing that failed. Errors stay until dismissed; everything else
    /// still fades.
    PushError(String),
    /// Dismiss the oldest sticky toast — what a click on one does.
    DismissOldest,
    /// The 3D view's rectangle: toasts stack in its lower right corner, so they never lie over the Content Drawer's
    /// buttons or a panel's controls.
    Anchor(Rect),
}

/// Room left under the lowest toast in the 3D view: its axis widget sits in the lower right corner.
const VIEW_BOTTOM_CLEARANCE: f32 = 96.0;
/// A view smaller than this cannot hold a toast stack; they go to the window's corner then.
const VIEW_MIN: Vec2 = Vec2::new(240.0, 200.0);

/// Where the toasts stack, and the y the lowest one ends at: the 3D view's lower right corner above its axis widget
/// when the view is known and big enough, otherwise the window's corner above the status bar.
fn stack_area(window: Rect, view: Option<Rect>) -> (Rect, f32) {
    match view.filter(|v| v.w >= VIEW_MIN.x && v.h >= VIEW_MIN.y && v.w.is_finite() && v.h.is_finite()) {
        Some(v) => (v, v.y + v.h - VIEW_BOTTOM_CLEARANCE),
        None => (window, window.y + window.h - 48.0),
    }
}

/// One toast. `sticky` is the whole of the CONTROL-I change: a sticky toast is
/// exempt from the four-second prune and paints at full opacity forever.
struct Toast {
    text: String,
    raised: Instant,
    sticky: bool,
}

/// Seconds a notification stays up (Phase ALYX-D: the Notification Time preference), as `f32` bits.
static LIFETIME_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x4080_0000); // 4.0

/// Set how long notifications stay on screen (clamped to 1..=30 seconds).
pub fn set_lifetime(seconds: f32) {
    LIFETIME_BITS.store(seconds.clamp(1.0, 30.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

fn lifetime() -> Duration {
    Duration::from_secs_f32(f32::from_bits(LIFETIME_BITS.load(std::sync::atomic::Ordering::Relaxed)))
}

pub struct ToastHost {
    items: Vec<Toast>,
    font_id: u8,
    /// The 3D view's rectangle, once the shell has said it.
    anchor: Option<Rect>,
}

impl ToastHost {
    fn prune(&mut self) {
        let now = Instant::now();
        self.items.retain(|toast| {
            toast.sticky || now.duration_since(toast.raised) < lifetime()
        });
    }

    /// Whether anything is still on screen. Used by the tests, and by the
    /// shell to decide whether the host needs painting at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// How many sticky toasts are waiting to be dismissed.
    #[must_use]
    pub fn sticky_count(&self) -> usize {
        self.items.iter().filter(|toast| toast.sticky).count()
    }
}

impl Control for ToastHost {
    // MORROWIND-I. A toast is the reason `Politeness` exists: it appears
    // without taking focus, so a reader that only speaks on focus change never
    // mentions it, and the user never learns that the save failed.
    fn role(&self) -> crate::a11y::Role {
        crate::a11y::Role::Alert
    }

    fn measure_override(&self, _widget: &Widget, _ctx: &mut LayoutCtx, available: Vec2) -> Vec2 {
        available
    }

    fn draw(&self, widget: &Widget, ctx: &mut DrawingContext) {
        let b = widget.screen_bounds();
        let now = Instant::now();
        let visible: Vec<&Toast> = self
            .items
            .iter()
            .filter(|toast| {
                toast.sticky || now.duration_since(toast.raised) < lifetime()
            })
            .collect();
        let (area, mut bottom) = stack_area(b, self.anchor);
        for toast in visible.iter().rev() {
            let text = &toast.text;
            let age = now.duration_since(toast.raised).as_secs_f32();
            let alpha = if toast.sticky || ctx.motion.reduced_motion() {
                255
            } else if age > lifetime().as_secs_f32() - 1.0 {
                ((lifetime().as_secs_f32() - age) * 255.0).clamp(0.0, 255.0) as u8
            } else {
                230
            };
            let width = (area.w - 32.0).clamp(80.0, 420.0);
            let lines = crate::widgets::text::wrap_lines(text, width - 24.0, |line| {
                ctx.font_atlas.measure_text(line, 12.0, self.font_id).x
            });
            let line_height = ctx
                .font_atlas
                .measure_text("Mg", 12.0, self.font_id)
                .y
                .max(14.0)
                + 3.0;
            let h = lines.len().max(1) as f32 * line_height + 16.0;
            let w = (lines
                .iter()
                .map(|line| ctx.font_atlas.measure_text(line, 12.0, self.font_id).x)
                .fold(0.0, f32::max)
                + 24.0)
                .clamp(120.0f32.min(width), width);
            let x = area.x + area.w - w - 16.0;
            let y = bottom - h;
            if y < area.y {
                break;
            }
            bottom = y - 8.0;
            let enter = if ctx.motion.reduced_motion() {
                1.0
            } else {
                (age / 0.18).clamp(0.0, 1.0)
            };
            let alpha = (alpha as f32 * enter) as u8;
            // Phase 27-D: a toast is the top rung of the elevation ladder, so
            // it reads as above the modal rather than pasted onto the status bar.
            let t = theme::active();
            let rect = Rect::new(x, y, w, h);
            let radii = [t.geometry.radius_popup; 4];
            let mut lifted = t.elevation.toast;
            // Fade the shadow out with the toast itself.
            lifted.alpha *= alpha as f32 / 255.0;
            ctx.push_drop_shadow_rounded(rect, radii, lifted);
            ctx.push_primitive(
                crate::primitive::Primitive::fill(
                    rect,
                    theme::with_alpha(t.semantic.surface.popup.bytes(), alpha),
                )
                .with_radii(radii)
                .with_border(
                    t.geometry.stroke_hairline,
                    t.semantic.border.default.bytes(),
                ),
                None,
            );
            let color = if toast.sticky {
                t.semantic.status.error.bytes()
            } else {
                t.semantic.text.primary.bytes()
            };
            ctx.push_clip_rect(rect);
            for (index, line) in lines.iter().enumerate() {
                ctx.push_text(
                    line,
                    Vec2::new(x + 12.0, y + 8.0 + index as f32 * line_height),
                    self.font_id,
                    12.0,
                    theme::with_alpha(color, alpha),
                );
            }
            ctx.pop_clip_rect();
        }
    }

    fn handle_routed_message(
        &mut self,
        _widget: &mut Widget,
        msg: &mut UiMessage,
        _emit: &mut Vec<UiMessage>,
    ) {
        match msg.data::<ToastMessage>() {
            Some(ToastMessage::Push(text)) => {
                self.items.push(Toast {
                    text: text.clone(),
                    raised: Instant::now(),
                    sticky: false,
                });
                msg.handled = true;
            }
            Some(ToastMessage::PushError(text)) => {
                self.items.push(Toast {
                    text: text.clone(),
                    raised: Instant::now(),
                    sticky: true,
                });
                msg.handled = true;
            }
            Some(ToastMessage::DismissOldest) => {
                if let Some(index) = self.items.iter().position(|toast| toast.sticky) {
                    self.items.remove(index);
                }
                msg.handled = true;
            }
            Some(ToastMessage::Anchor(view)) => {
                self.anchor = Some(*view);
                msg.handled = true;
            }
            None => {}
        }
        self.prune();
    }
}

pub struct ToastHostBuilder {
    widget: WidgetBuilder,
    font_id: u8,
}

impl ToastHostBuilder {
    pub fn new(widget: WidgetBuilder) -> Self {
        Self { widget, font_id: 0 }
    }
    pub fn with_font_id(mut self, id: u8) -> Self {
        self.font_id = id;
        self
    }
    pub fn build(self) -> UiNode {
        UiNode::new(
            self.widget
                .with_hit_test_visibility(false)
                .with_background(theme::TRANSPARENT)
                .build(),
            Box::new(ToastHost {
                items: Vec::new(),
                font_id: self.font_id,
                anchor: None,
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host() -> ToastHost {
        ToastHost {
            items: Vec::new(),
            font_id: 0,
            anchor: None,
        }
    }

    /// Toasts stack in the 3D view's lower right corner, above its axis widget: before, they stood in the window's
    /// corner, over the Content Drawer's buttons. With no view, or one too small, the window's corner stays.
    #[test]
    fn toasts_stack_in_the_view_not_over_the_drawer() {
        let window = Rect::new(0.0, 0.0, 1600.0, 900.0);
        // The gym's layout: the view between the side panels, the drawer below it from y 655.
        let view = Rect::new(286.0, 68.0, 969.0, 584.0);
        let (area, bottom) = stack_area(window, Some(view));
        assert_eq!(area, view);
        assert!(bottom < 655.0 - 90.0, "the lowest toast must end above the axis widget and the drawer");
        assert!(bottom > view.y + view.h / 2.0, "toasts stay in the lower half of the view");
        assert_eq!(stack_area(window, None), (window, 852.0));
        assert_eq!(stack_area(window, Some(Rect::new(0.0, 0.0, 100.0, 50.0))).0, window);
        let mut anchored = host();
        push(&mut anchored, ToastMessage::Anchor(view));
        assert_eq!(anchored.anchor, Some(view));
    }

    fn push(host: &mut ToastHost, message: ToastMessage) {
        let mut widget = WidgetBuilder::new().build();
        let mut msg = UiMessage::new(
            widget.handle,
            crate::message::MessageDirection::ToWidget,
            message,
        );
        host.handle_routed_message(&mut widget, &mut msg, &mut Vec::new());
    }

    /// The CONTROL-I change: a four-second failure notice is one you miss
    /// while looking at the thing that failed.
    #[test]
    fn an_error_toast_outlives_the_prune_and_an_ordinary_one_does_not() {
        let mut host = host();
        push(&mut host, ToastMessage::Push("Scene saved".into()));
        push(&mut host, ToastMessage::PushError("Import failed".into()));
        assert_eq!(host.items.len(), 2);
        assert_eq!(host.sticky_count(), 1);

        // Age both past the four-second window.
        let old = Instant::now() - Duration::from_secs(10);
        for toast in &mut host.items {
            toast.raised = old;
        }
        host.prune();
        assert_eq!(host.items.len(), 1, "only the error survives");
        assert!(host.items[0].sticky);
    }

    #[test]
    fn dismiss_removes_the_oldest_error_and_leaves_the_rest() {
        let mut host = host();
        push(&mut host, ToastMessage::PushError("first".into()));
        push(&mut host, ToastMessage::PushError("second".into()));
        push(&mut host, ToastMessage::DismissOldest);
        assert_eq!(host.sticky_count(), 1);
        assert_eq!(host.items[0].text, "second");

        push(&mut host, ToastMessage::DismissOldest);
        assert!(host.is_empty());
        // Dismissing an empty host is a no-op rather than a panic.
        push(&mut host, ToastMessage::DismissOldest);
        assert!(host.is_empty());
    }
}
