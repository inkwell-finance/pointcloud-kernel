//! Runtime control of a running engine: morphs, transports, signals, pausing, new assets and
//! objects, and render-setting changes.

use std::time::Duration;

use pck_core::transport::Transport;
use pck_script::runtime::{ObjectId, SpawnOptions};

use super::{setup, Engine};
use crate::assets::AssetSpec;
use crate::error::EngineError;
use crate::events::Delivery;
use crate::scene::{ExecDesc, ObjectDesc, RenderDesc};

/// Steps `set_morph` waits for a target asset and its transport before giving up.
const MORPH_WAIT_STEPS: u32 = 120_000;

impl Engine {
    fn require_object(&self, name: &str) -> Result<ObjectId, EngineError> {
        self.object_id(name)
            .ok_or_else(|| EngineError::UnknownObject(name.to_string()))
    }

    /// Drains the runtime's events into the object table through a reusable buffer; the events
    /// are also kept (cloned, which only bumps name refcounts) for the next step report. Steps
    /// without events touch nothing; the report's owned list allocates once on steps with events.
    pub(super) fn process_events(&mut self) -> Result<(), EngineError> {
        self.runtime.drain_events_into(&mut self.event_buf);
        if self.event_buf.is_empty() {
            return Ok(());
        }
        self.carry.extend_from_slice(&self.event_buf);
        for event in &self.event_buf {
            self.objects.on_event(
                &self.ctx,
                &mut self.buffers,
                &self.assets,
                event,
                &self.scene.render,
            )?;
        }
        Ok(())
    }

    /// Pins (`t < 1`), completes (`t >= 1`) or clears (`target = None`) the morph of `object`.
    ///
    /// Blocks until the target asset and the transport from the object's current source are
    /// delivered, then applies the change and processes its events at once, so the next
    /// `render` shows the settled state.
    pub fn set_morph(
        &mut self,
        object: &str,
        target: Option<&str>,
        t: f32,
    ) -> Result<(), EngineError> {
        let id = self.require_object(object)?;
        self.touch_assets();
        if let Some(target) = target {
            if self.assets.status(target).is_none() {
                return Err(EngineError::UnknownAsset(target.to_string()));
            }
            self.await_transport(id, target)?;
        }
        self.runtime.set_morph(id, target, t);
        self.pick_dirty = true;
        self.process_events()
    }

    /// Steps with `dt = 0` until `target` and the transport to it are delivered.
    fn await_transport(&mut self, id: ObjectId, target: &str) -> Result<(), EngineError> {
        let fitted = self.fitted.get(id.0 as usize).copied().unwrap_or(false);
        let options = setup::transport_options(&self.scene.render);
        for _ in 0..MORPH_WAIT_STEPS {
            let source = self
                .runtime
                .state(id)
                .map(|s| s.source.clone())
                .ok_or_else(|| EngineError::UnknownObject(format!("#{}", id.0)))?;
            self.assets.request(&source)?;
            self.assets.request(target)?;
            self.assets
                .request_transport(&source, target, fitted, &options)?;
            let ready = self.assets.is_ready(&source)
                && self.assets.is_ready(target)
                && self.assets.transport_ready(&source, target, fitted);
            if ready {
                return Ok(());
            }
            self.step(0.0)?;
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(EngineError::Config(format!(
            "timed out waiting for asset `{target}` and its transport"
        )))
    }

    /// Installs a transport for the pair as already delivered, replacing any job.
    pub fn set_transport(
        &mut self,
        from: &str,
        to: &str,
        fitted: bool,
        transport: Transport,
    ) -> Result<(), EngineError> {
        self.touch_assets();
        self.host_generation += 1;
        self.pick_dirty = true;
        self.assets.set_transport(from, to, fitted, transport)
    }

    /// Raises an external signal, visible to scripts at the next step. A live run records it in
    /// the event log at that step so a replay raises it at the same point.
    pub fn raise_signal(&mut self, name: &str) {
        if !self.replay {
            self.log
                .record(self.step_index + 1, Delivery::Signal(name.to_string()));
        }
        self.runtime.raise_signal(name);
    }

    /// Pauses or resumes one object's clock and timeline.
    pub fn set_paused(&mut self, object: &str, paused: bool) -> Result<(), EngineError> {
        let id = self.require_object(object)?;
        self.runtime.set_paused(id, paused);
        self.pick_dirty = true;
        Ok(())
    }

    /// Declares a new asset; it is requested when an object or script first needs it.
    pub fn add_asset(&mut self, id: &str, spec: AssetSpec) -> Result<(), EngineError> {
        self.touch_assets();
        self.assets.define(id, spec)
    }

    /// Adds an object: compiles its script, spawns it, registers it and requests its source.
    pub fn add_object(&mut self, desc: ObjectDesc) -> Result<ObjectId, EngineError> {
        if desc.name.is_empty() || self.by_name.contains_key(&desc.name) {
            return Err(EngineError::Scene(format!(
                "object name `{}` is empty or already used",
                desc.name
            )));
        }
        if desc.script.is_some() && desc.script_file.is_some() {
            return Err(EngineError::Scene(format!(
                "object `{}` sets both `script` and `script_file`",
                desc.name
            )));
        }
        if desc.script.is_none() && desc.script_file.is_some() {
            return Err(EngineError::Scene(format!(
                "object `{}` names a script_file that was not inlined; use SceneDesc::load",
                desc.name
            )));
        }
        crate::scene::validate_object_with(self.scene.render.atoms_log2, &desc, |id| {
            self.assets.status(id).is_some()
        })?;
        self.assets.request(&desc.source)?;
        let script = pck_script::compile(desc.script.as_deref().unwrap_or(""))?;
        let id = self.runtime.spawn(
            &desc.name,
            &desc.source,
            &script,
            SpawnOptions {
                phase: desc.phase,
                speed: desc.speed,
                position: desc.position,
                rotation: desc.rotation,
                scale: desc.scale,
            },
        );
        if let Err(e) = self.objects.add(
            &self.ctx,
            &mut self.buffers,
            &desc,
            &script,
            id,
            self.scene.render.atoms_log2,
        ) {
            // Do not leave a runtime object without a table entry behind.
            self.runtime.remove(id);
            return Err(e);
        }
        self.by_name.insert(desc.name.clone(), id);
        self.set_fitted(id, desc.fit.is_some());
        self.jit.dirty = true;
        self.pick_dirty = true;
        self.touch_assets();
        Ok(id)
    }

    /// Records whether object `id` places shapes by their fit transform (indexed by runtime id,
    /// which is never reused).
    pub(super) fn set_fitted(&mut self, id: ObjectId, fitted: bool) {
        let i = id.0 as usize;
        if self.fitted.len() <= i {
            self.fitted.resize(i + 1, false);
        }
        self.fitted[i] = fitted;
    }

    /// Replaces the render settings: validates them, resizes the kernel if the frame size
    /// changed, applies the post-chain toggles and resets accumulation.
    ///
    /// `atoms_log2` cannot change because the assets are already baked with it.
    pub fn set_render(&mut self, render: RenderDesc) -> Result<(), EngineError> {
        if render.atoms_log2 != self.scene.render.atoms_log2 {
            return Err(EngineError::Config(format!(
                "render.atoms_log2 cannot change from {} to {} after construction",
                self.scene.render.atoms_log2, render.atoms_log2
            )));
        }
        let check = crate::scene::SceneDesc {
            render: render.clone(),
            ..crate::scene::SceneDesc::default()
        };
        check.validate()?;
        let passes_changed = render.post_passes != self.scene.render.post_passes;
        if passes_changed {
            let applied = setup::sync_user_passes(
                &mut self.kernel,
                &self.ctx,
                &mut self.user_passes,
                &render,
            );
            if let Err(e) = applied {
                // Put the previous passes back; the new list is rejected as a whole.
                let _ = setup::sync_user_passes(
                    &mut self.kernel,
                    &self.ctx,
                    &mut self.user_passes,
                    &self.scene.render,
                );
                return Err(e);
            }
        }
        let new_profile = self
            .math_profile_override
            .unwrap_or_else(|| render.math_profile.into());
        let profile_changed = new_profile != self.math_profile;
        if profile_changed {
            if let Err(e) = self
                .kernel
                .set_math_profile(&self.ctx, &self.buffers, new_profile)
            {
                if passes_changed {
                    let _ = setup::sync_user_passes(
                        &mut self.kernel,
                        &self.ctx,
                        &mut self.user_passes,
                        &self.scene.render,
                    );
                }
                return Err(e.into());
            }
        }
        let resized =
            render.width != self.scene.render.width || render.height != self.scene.render.height;
        if resized {
            if let Err(e) =
                self.kernel
                    .resize(&self.ctx, &self.buffers, render.width, render.height)
            {
                if profile_changed {
                    let _ =
                        self.kernel
                            .set_math_profile(&self.ctx, &self.buffers, self.math_profile);
                }
                if passes_changed {
                    let _ = setup::sync_user_passes(
                        &mut self.kernel,
                        &self.ctx,
                        &mut self.user_passes,
                        &self.scene.render,
                    );
                }
                return Err(e.into());
            }
        }
        if profile_changed {
            self.probe = None;
            self.math_profile = new_profile;
            self.jit.requested.clear();
            self.jit.failed.clear();
            self.jit.dirty = true;
        }
        if render.mode != self.scene.render.mode {
            self.jit.dirty = true;
        }
        if render.exec != self.scene.render.exec && render.exec != ExecDesc::Vm {
            let kernel = &self.kernel;
            self.jit.requested.retain(|&h, mask| {
                *mask = super::jit::installed_mask(kernel, h, *mask);
                *mask != 0
            });
            self.jit.failed.clear();
            self.jit.dirty = true;
        }
        setup::apply_post(&mut self.kernel, &render);
        self.scene.render = render;
        self.force_reset = true;
        self.pick_dirty = true;
        Ok(())
    }
}
