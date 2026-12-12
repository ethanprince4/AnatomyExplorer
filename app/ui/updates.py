"""Background delivery with an optional restart after update verification."""
import logging
import threading
import time

from PySide6.QtCore import QEvent, QObject, QTimer, Signal, Qt
from shiboken6 import isValid
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QMessageBox, QPushButton, QVBoxLayout

from ..config import FROZEN
from ..updater import CloudflareSource, UpdateError, installed_metadata, manifest_channel, store_for


class UpdateController(QObject):
    completed = Signal(object)
    message = Signal(str)
    replaced = Signal(object)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.busy = False
        self.worker_generation = 0
        self.result = None
        self.dialog = None
        self.launch_check_started = False
        self.notified_ready = None
        self.ready_notice = None
        self.closed = threading.Event()
        window.installEventFilter(self)
        # Event.set remains safe even after the QObject wrappers are destroyed.
        window.destroyed.connect(self.closed.set)
        self.completed.connect(self.finish)
        self.message.connect(self.show_message)
        self.replaced.connect(self.finish_replace)
        self.replacing = False
        self.replace_notice = None
        self.automatic_timer = QTimer(self)
        self.automatic_timer.setSingleShot(True)
        self.automatic_timer.timeout.connect(self.automatic)
        self.automatic_timer.start(3000)
        self.replace_timer = QTimer(self)      # a child timer dies with the controller
        self.replace_timer.setSingleShot(True)
        self.replace_timer.timeout.connect(self.offer_replace)
        self.replace_timer.start(8000)

    def eventFilter(self, watched, event):
        # Cocoa can deliver a final event while the Python wrapper's fields
        # are being cleared. Never dereference absent state or call a deleted
        # QObject's base implementation from that callback.
        window = getattr(self, "window", None)
        closed = getattr(self, "closed", None)
        if window is None or closed is None:
            return False
        if watched is window and event.type() == QEvent.Close:
            closed.set()
            for timer in (getattr(self, "automatic_timer", None), getattr(self, "replace_timer", None)):
                if timer is not None and isValid(timer):
                    timer.stop()
            if isValid(watched) and isValid(self):
                watched.removeEventFilter(self)
            self.dialog = None
        return False

    def deliver(self, signal, payload):
        if not self.closed.is_set():
            try:
                signal.emit(payload)
            except RuntimeError:
                # Qt may delete the wrapper between the guard and emission.
                self.closed.set()

    def show_message(self, message):
        if not self.closed.is_set() and self.dialog and isValid(self.dialog):
            self.dialog.status.setText(message)

    def automatic(self):
        if self.closed.is_set():
            return
        if not self.window.qsettings.value("updates/automatic", True, type=bool):
            self.automatic_timer.stop()
            return
        if self.busy:
            return
        # A persisted last-success timestamp must never suppress a new launch.
        # Manual checks count as this launch's attempt too.
        if not self.launch_check_started:
            self.check()
            return
        if not self.result or self.result.get("status") != "error":
            self.automatic_timer.stop()
            return
        # Failed attempts may retry within this session using bounded backoff.
        settings = self.window.qsettings
        now = time.time()
        attempt = settings.value("updates/last_attempt", 0, type=float)
        failures = max(1, settings.value("updates/consecutive_failures", 0, type=int))
        due = attempt + min(15 * 60 * 2 ** min(failures - 1, 5), 6 * 3600)
        if due > now:
            self.automatic_timer.start(max(1000, min(round((due - now) * 1000), 24 * 3600 * 1000)))
        else:
            self.check()

    def check(self):
        if self.closed.is_set() or self.busy:
            return
        self.launch_check_started = True
        self.automatic_timer.stop()
        self.busy = True
        self.worker_generation += 1
        generation = self.worker_generation
        self.result = None
        self.window.qsettings.setValue("updates/last_attempt", time.time())
        self.message.emit("Checking for updates… You can keep studying.")

        def work():
            if self.closed.is_set():
                return
            token = None
            try:
                store = store_for()
                token = store.policy()
                source = CloudflareSource(channel=token[0])
                state = store.state()
                if state.get("rollback_requested"):
                    result = {"status": "returning",
                              "return_to_stable": bool(state.get("return_to_stable"))}
                elif state.get("pending"):
                    pending = store.verify(store.path(state["pending"]))
                    if manifest_channel(pending) != token[0]:
                        raise UpdateError("Pending update differs from the selected channel")
                    result = {"status": "ready", "version": pending["version"], "downloaded": 0}
                else:
                    manifest = source.latest()
                    if manifest is None:
                        result = {"status": "current"}
                    elif (state.get("failed") or "").startswith(manifest["version"] + "-"):
                        result = {"status": "error", "error": "This release was rolled back. The working version is retained; wait for a newer release."}
                    else:
                        result = store.prepare(manifest, source, lambda text: self.deliver(self.message, text), policy_token=token)
            except Exception as exc:
                result = {"status": "error", "error": str(exc)}
            result["policy"] = token
            if not self.closed.is_set():
                try:
                    self.deliver(self.completed, (generation, result))
                except RuntimeError:
                    self.closed.set()

        threading.Thread(target=work, name="LayeredHuman-update", daemon=True).start()

    def finish(self, completion):
        if self.closed.is_set():
            return
        generation, result = completion
        if generation != self.worker_generation or not self.busy:
            return
        self.busy = False
        if result.get("policy") is not None and tuple(result["policy"]) != store_for().policy():
            self.result = None
            self.show_message("Update choice changed. Checking the current selection.")
            QTimer.singleShot(0, self.check)
            return
        self.result = result
        settings = self.window.qsettings
        if result["status"] in {"ready", "current", "returning"}:
            settings.setValue("updates/last_success", time.time())
            settings.setValue("updates/consecutive_failures", 0)
        elif result["status"] == "error":
            settings.setValue("updates/consecutive_failures", settings.value("updates/consecutive_failures", 0, type=int) + 1)
        self.render_result(result)
        if result["status"] == "ready":
            self.notify_ready(result)
        self.automatic()

    def render_result(self, result):
        """Display only; reopening never completes a running worker."""
        if self.closed.is_set():
            return
        channel = "Experimental preview" if store_for().policy()[0] == "experimental" else "Stable"
        if result["status"] == "ready":
            text = f"{channel} version {result['version']} is ready. It will open next time you launch Layered Human."
            if result.get("downloaded"):
                text += f" Downloaded {result['downloaded'] / 1024**2:.1f} MiB."
            self.window.statusBar().showMessage(text, 20000)
        elif result["status"] == "current":
            text = f"No newer {channel.lower()} update is available."
        elif result["status"] == "returning":
            text = ("Your retained stable version will open on the next launch. Your study data will be kept."
                    if result.get("return_to_stable", True) else
                    "Your previous version will open on the next launch. Your study data will be kept.")
        elif result["status"] == "cancelled":
            text = "The download was cancelled because the update channel changed. Your running version is unchanged."
        else:
            text = "Update unavailable: " + result["error"] + "\nYour installed version and study data are unchanged. You can retry later."
        self.show_message(text)
        if self.dialog and isValid(self.dialog) and hasattr(self.dialog, "restart_button"):
            self.dialog.restart_button.setEnabled(result["status"] == "ready" and not self.busy)

    def dismiss_ready_notice(self):
        notice = self.ready_notice
        self.ready_notice = None
        if notice is not None and isValid(notice):
            notice.close()
        if self.dialog and isValid(self.dialog) and hasattr(self.dialog, "restart_button"):
            self.dialog.restart_button.setEnabled(False)

    def notify_ready(self, result):
        if self.closed.is_set() or not isValid(self.window):
            return
        key = (tuple(result.get("policy") or ()), result["version"])
        if key == self.notified_ready:
            return
        self.notified_ready = key
        notice = QMessageBox(self.window)
        notice.setWindowTitle("Layered Human update ready")
        notice.setText(f"Version {result['version']} has downloaded and is ready to apply.")
        notice.setInformativeText("Restart to apply the update, or keep studying and apply it on your next launch.")
        restart = notice.addButton("Restart to apply", QMessageBox.AcceptRole)
        later = notice.addButton("Not now", QMessageBox.RejectRole)
        notice.setDefaultButton(later)
        notice.setEscapeButton(later)
        notice.setWindowModality(Qt.NonModal)
        notice.setAttribute(Qt.WA_DeleteOnClose)
        self.ready_notice = notice
        def chosen(button):
            if button is restart and not self.closed.is_set():
                self.restart_now()
        def finished(unused):
            if self.ready_notice is notice:
                self.ready_notice = None
        notice.buttonClicked.connect(chosen)
        notice.finished.connect(finished)
        notice.show()

    def restart_now(self):
        if self.closed.is_set() or self.busy or not self.result or self.result.get("status") != "ready":
            return
        from ..restart import prepare_restart
        try:
            request = prepare_restart(self.result.get("policy"))
        except (OSError, UpdateError) as exc:
            self.show_message("Could not start restart: " + str(exc))
            self.window.statusBar().showMessage("Could not restart; your current session is unchanged.", 10000)
            return
        old_dialog = self.dialog
        try:
            accepted = self.window.close()  # Run the normal study/settings save path.
        except Exception:
            request.cancel()
            raise
        if not accepted:
            request.cancel()
            # The close event filter ran, but the window vetoed the close.
            self.closed.clear()
            self.window.installEventFilter(self)
            self.dialog = old_dialog if old_dialog and isValid(old_dialog) else None
            self.show_message("Restart cancelled. The downloaded update remains ready.")
            return
        try:
            request.arm()
        except (OSError, UpdateError) as exc:
            request.cancel()
            QMessageBox.warning(None, "Layered Human restart",
                                "Open Layered Human normally to finish applying the update. "
                                "Your study data is retained.\n\n" + str(exc))

    def offer_replace(self):
        """Mac: offer once per version to copy the running update over the app in Applications, whose Finder
        version and icon otherwise stay those of the release first installed."""
        if self.closed.is_set() or self.replacing or not isValid(self.window):
            return
        settings = self.window.qsettings
        if not settings.value("updates/offer_replace", True, type=bool):
            return
        try:
            version = store_for().replaceable_base()
        except (OSError, ValueError, UpdateError):
            return
        if version is None or settings.value("updates/replace_declined", "", type=str) == version:
            return
        notice = QMessageBox(self.window)
        notice.setWindowTitle("Update the app in Applications?")
        notice.setText(f"You are running version {version}, but the app in your Applications folder is still "
                       "the version you first installed, so Finder shows its old version and icon.")
        notice.setInformativeText("Replace it with this version? Your notes and progress are kept, and you can "
                                  "keep studying while it copies.")
        replace = notice.addButton("Replace", QMessageBox.AcceptRole)
        later = notice.addButton("Not now", QMessageBox.RejectRole)
        never = notice.addButton("Don't ask again", QMessageBox.DestructiveRole)
        notice.setDefaultButton(replace)
        notice.setEscapeButton(later)
        notice.setWindowModality(Qt.NonModal)
        notice.setAttribute(Qt.WA_DeleteOnClose)
        self.replace_notice = notice

        def chosen(button):
            if button is replace:
                self.replace_base()
            elif button is never:
                settings.setValue("updates/offer_replace", False)
            else:
                settings.setValue("updates/replace_declined", version)

        def finished(unused):
            if self.replace_notice is notice:
                self.replace_notice = None

        notice.buttonClicked.connect(chosen)
        notice.finished.connect(finished)
        notice.show()

    def replace_base(self):
        if self.closed.is_set() or self.replacing:
            return
        self.replacing = True
        self.window.statusBar().showMessage("Replacing the app in Applications… You can keep studying.")
        if self.dialog and isValid(self.dialog) and hasattr(self.dialog, "replace_button"):
            self.dialog.replace_button.setEnabled(False)

        def work():
            try:
                result = {"version": store_for().replace_base(lambda text: self.deliver(self.message, text))}
            except Exception as exc:
                result = {"error": str(exc)}
            self.deliver(self.replaced, result)

        threading.Thread(target=work, name="LayeredHuman-replace", daemon=True).start()

    def finish_replace(self, result):
        self.replacing = False
        if self.closed.is_set() or not isValid(self.window):
            return
        if "error" in result:
            text = ("Could not replace the app in Applications: " + result["error"] +
                    "\nThe app you are running and your study data are unchanged.")
        else:
            text = (f"The app in Applications is now version {result['version']}. "
                    "It opens as this version from now on.")
        self.window.statusBar().showMessage(text.splitlines()[0], 20000)
        self.show_message(text)
        if self.dialog and isValid(self.dialog) and hasattr(self.dialog, "replace_button"):
            self.dialog.replace_button.setEnabled("error" in result)

    def open_dialog(self):
        if self.closed.is_set():
            return
        dlg = QDialog(self.window)
        dlg.setWindowTitle("Layered Human updates")
        dlg.setMinimumWidth(460)
        lay = QVBoxLayout(dlg)
        intro = QLabel("Updates download changed parts in the background. They open on your next launch; your current study session keeps running. Some releases change large assets and need a larger download.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        automatic = QCheckBox("Check and download automatically on every launch")
        automatic.setChecked(self.window.qsettings.value("updates/automatic", True, type=bool))
        def change_automatic(on):
            self.window.qsettings.setValue("updates/automatic", on)
            if on:
                self.automatic()
            else:
                self.automatic_timer.stop()

        automatic.toggled.connect(change_automatic)
        lay.addWidget(automatic)
        store = store_for()
        current = installed_metadata(store.active())
        installed = QLabel(f"Running: {'Experimental preview' if manifest_channel(current) == 'experimental' else 'Stable'} {current['version']}\nUpdate channel: {store.policy()[0].title()}")
        installed.setWordWrap(True)
        lay.addWidget(installed)
        experimental = QCheckBox("Enable experimental stuff (model previews)")
        experimental.setChecked(store.policy()[0] == "experimental")
        experimental.setToolTip("Includes unfinished model previews. Stable is the default. You can return to stable without losing notes or progress.")
        lay.addWidget(experimental)
        warning = QLabel("Experimental previews may be incomplete or change substantially. They are clearly marked prereleases; stable updates never include them. Turning this off cancels pending preview delivery and returns to stable on your next launch.")
        warning.setWordWrap(True)
        lay.addWidget(warning)
        dlg.status = QLabel("Ready to check. An internet connection is needed only for updates.")
        dlg.status.setWordWrap(True)
        lay.addWidget(dlg.status)
        check = QPushButton("Check and download now")
        check.clicked.connect(self.check)
        lay.addWidget(check)
        dlg.restart_button = QPushButton("Restart to apply")
        dlg.restart_button.setEnabled(bool(self.result and self.result.get("status") == "ready" and not self.busy))
        dlg.restart_button.clicked.connect(self.restart_now)
        lay.addWidget(dlg.restart_button)

        def change_channel(on):
            try:
                store.set_channel("experimental" if on else "stable")
                self.result = None
                self.dismiss_ready_notice()
                installed.setText(f"Running: {'Experimental preview' if manifest_channel(current) == 'experimental' else 'Stable'} {current['version']}\nUpdate channel: {store.policy()[0].title()}")
                dlg.status.setText("Experimental previews enabled for this installation. Checking for a preview." if on else
                                   "Stable selected. Pending previews are cancelled; your study session keeps running.")
                self.check()
            except (OSError, UpdateError, ValueError) as exc:
                experimental.blockSignals(True)
                experimental.setChecked(store.policy()[0] == "experimental")
                experimental.blockSignals(False)
                dlg.status.setText(str(exc))

        experimental.toggled.connect(change_channel)
        stable = QPushButton("Return to stable on next launch")
        stable.setEnabled(manifest_channel(current) == "experimental" or experimental.isChecked())

        def return_stable():
            if experimental.isChecked():
                experimental.setChecked(False)
            else:
                change_channel(False)  # a fresh preview install defaults to stable

        stable.clicked.connect(return_stable)
        experimental.toggled.connect(lambda on: stable.setEnabled(on or manifest_channel(current) == "experimental"))
        lay.addWidget(stable)
        revert = QPushButton("Use the previous version on next launch")
        revert.setEnabled(store_for().state().get("current") is not None)

        def rollback():
            try:
                store_for().request_rollback()
                self.result = None
                self.dismiss_ready_notice()
                dlg.status.setText("The previous version will open on your next launch. Your study data will be kept.")
                revert.setEnabled(False)
            except (OSError, UpdateError) as exc:
                dlg.status.setText(str(exc))

        revert.clicked.connect(rollback)
        lay.addWidget(revert)
        try:
            replaceable = store.replaceable_base()
        except (OSError, ValueError, UpdateError):
            replaceable = None
        if replaceable is not None:
            dlg.replace_button = QPushButton(f"Replace the app in Applications with version {replaceable}")
            dlg.replace_button.setToolTip("Finder then shows the current version and icon. Your study data is kept.")
            dlg.replace_button.setEnabled(not self.replacing)
            dlg.replace_button.clicked.connect(self.replace_base)
            lay.addWidget(dlg.replace_button)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        self.dialog = dlg
        if self.busy:
            self.show_message("Checking for updates. You can keep studying.")
        elif self.result:
            self.render_result(self.result)
        dlg.exec()
        self.dialog = None


def attach_updates(window):
    import sys
    if FROZEN and sys.platform in {"win32", "darwin"}:
        try:
            manifest = installed_metadata(store_for().active())
        except (OSError, ValueError, UpdateError) as exc:
            # A copy without its update manifest (an unpacked build, a damaged install) still runs; it only cannot
            # check its integrity or update itself, so it gets no Updates menu and no background checks.
            logging.getLogger(__name__).warning("Updates disabled: the install's update manifest is unreadable (%s)", exc)
            return
        if manifest_channel(manifest) == "experimental":
            window.setWindowTitle(window.windowTitle() + " — Experimental model preview " + manifest["version"])
        window.update_controller = UpdateController(window)
        menu = window.menuBar().addMenu("&Updates")
        menu.addAction("Check for updates…", window.update_controller.open_dialog)
