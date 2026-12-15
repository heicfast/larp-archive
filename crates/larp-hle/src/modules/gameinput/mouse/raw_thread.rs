//! The mouse's raw input on a thread of its own (`mouse_raw_thread = 1` in
//! `controls.ini`, or `LARP_MOUSE_RAW_THREAD=1`; off by default).
//!
//! Without it, `WM_INPUT` goes to the title's window, and the title takes
//! that window's messages once a frame. A mouse reports every 1 ms or so,
//! but its counts reach the direct camera (`crate::mousehook`) only when the
//! title next empties its queue, so how much motion a frame's look gets
//! depends on where that falls against the look: one frame can get none and
//! the next two frames' worth, which at 20-30 fps is a visible stall and
//! jump while turning steadily.
//!
//! Here a message-only window on its own thread is registered for the
//! mouse with `RIDEV_INPUTSINK`, so each report is read the moment it
//! arrives. Each `WM_INPUT` goes through the same handling as before
//! ([`super::handle_window_message`], for the window that holds the
//! capture), only while the mouse is captured; buttons, the wheel and the
//! pointer keep coming to the title's window as before. The process has one
//! raw mouse registration: while this thread holds it the title's window is
//! not registered ([`super::os_register_raw_mouse`]). Once a second the
//! thread checks it still holds it; if another part of the process (a mod)
//! took it, the thread stops and the title's window is registered again on
//! its next message, as without this switch.
//!
//! The idea and the ownership check follow VODKA (`mouselook.rs`,
//! `start_raw_input_thread`), adapted to this module's capture handling.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::Input::{
    GetRegisteredRawInputDevices, RAWINPUTDEVICE, RIDEV_INPUTSINK, RegisterRawInputDevices,
};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// The thread holds the mouse's raw input now.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The ownership check's timer on the thread's window, and its period.
const OWNER_TIMER: usize = 1;
const OWNER_CHECK_MS: u32 = 1000;

/// Whether the raw-input thread holds the mouse's raw input now.
pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Where the process's mouse raw input goes, against the thread's window.
#[derive(Debug, PartialEq, Eq)]
enum MouseOwner {
    Ours,
    /// Another window (0: no window, the input follows the focus).
    Other(usize),
    Unregistered,
}

/// The owner of the generic-desktop mouse (page 1, usage 2) among
/// `(page, usage, target window)` registrations.
fn mouse_owner(devices: &[(u16, u16, usize)], ours: usize) -> MouseOwner {
    match devices.iter().find(|&&(page, usage, _)| page == 0x01 && usage == 0x02) {
        Some(&(_, _, target)) if target == ours => MouseOwner::Ours,
        Some(&(_, _, target)) => MouseOwner::Other(target),
        None => MouseOwner::Unregistered,
    }
}

/// The process's raw-input registrations (`None`: they could not be read).
fn registered() -> Option<Vec<(u16, u16, usize)>> {
    let mut list = vec![RAWINPUTDEVICE { usUsagePage: 0, usUsage: 0, dwFlags: 0, hwndTarget: std::ptr::null_mut() }; 8];
    for _ in 0..3 {
        let mut count = list.len() as u32;
        // SAFETY: `list` has room for `count` entries of the size given.
        let got = unsafe {
            GetRegisteredRawInputDevices(list.as_mut_ptr(), &mut count, size_of::<RAWINPUTDEVICE>() as u32)
        };
        if got != u32::MAX {
            list.truncate(got as usize);
            return Some(list.iter().map(|d| (d.usUsagePage, d.usUsage, d.hwndTarget as usize)).collect());
        }
        if count as usize <= list.len() {
            return None;
        }
        list.resize(count as usize, list[0]);
    }
    None
}

/// Whether the thread still holds the mouse; logs who took it otherwise.
/// An unreadable list keeps the thread (no registration fight on a guess).
fn still_ours(ours: usize) -> bool {
    let Some(devices) = registered() else { return true };
    match mouse_owner(&devices, ours) {
        MouseOwner::Ours => true,
        owner => {
            tracing::warn!(
                ?owner,
                "mouse: another part of the process took the raw mouse input; the raw-input thread stops and the game window reads the mouse again"
            );
            false
        }
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: usize, lparam: isize) -> isize {
    if msg == wm::WM_INPUT && super::is_captured() {
        let target = super::capture_hwnd();
        if target != 0 {
            // As if it had come to the window that holds the capture.
            let _ = std::panic::catch_unwind(|| {
                super::handle_window_message(target as HWND, msg, wparam, lparam)
            });
        }
    }
    // SAFETY: `WM_INPUT` must reach `DefWindowProcW` so the system frees its data.
    unsafe { wm::DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// Makes the window, registers the mouse to it and runs its messages until
/// the mouse is taken from it. Sends whether the registration worked.
fn run(ready: std::sync::mpsc::SyncSender<Result<(), String>>) {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    // SAFETY: this thread only; it reads a few bytes a millisecond, so a
    // busy CPU should not delay it behind the title's workers.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    let class: Vec<u16> = "LarpRawMouse\0".encode_utf16().collect();
    // SAFETY: null asks for this executable's module.
    let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
    let wc = wm::WNDCLASSEXW {
        cbSize: size_of::<wm::WNDCLASSEXW>() as u32,
        style: 0,
        lpfnWndProc: Some(wndproc),
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: instance,
        hIcon: std::ptr::null_mut(),
        hCursor: std::ptr::null_mut(),
        hbrBackground: std::ptr::null_mut(),
        lpszMenuName: std::ptr::null(),
        lpszClassName: class.as_ptr(),
        hIconSm: std::ptr::null_mut(),
    };
    // SAFETY: a filled class with a static procedure and a NUL-ended name.
    // An existing class (a second start) is fine.
    unsafe { wm::RegisterClassExW(&wc) };
    // SAFETY: a message-only window of this thread.
    let hwnd = unsafe {
        wm::CreateWindowExW(
            0,
            class.as_ptr(),
            std::ptr::null(),
            0,
            0,
            0,
            0,
            0,
            wm::HWND_MESSAGE,
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        )
    };
    if hwnd.is_null() {
        let _ = ready.send(Err(format!("CreateWindowExW: {}", std::io::Error::last_os_error())));
        return;
    }
    // SAFETY: a timer on this thread's own window.
    if unsafe { wm::SetTimer(hwnd, OWNER_TIMER, OWNER_CHECK_MS, None) } == 0 {
        let _ = ready.send(Err(format!("SetTimer: {}", std::io::Error::last_os_error())));
        // SAFETY: this thread's window.
        unsafe { wm::DestroyWindow(hwnd) };
        return;
    }
    let rid = RAWINPUTDEVICE { usUsagePage: 0x01, usUsage: 0x02, dwFlags: RIDEV_INPUTSINK, hwndTarget: hwnd };
    // Set first: the title's window must not take the registration back
    // between this call and the flag.
    ACTIVE.store(true, Ordering::Release);
    // SAFETY: one device entry for this thread's window.
    if unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) } == 0 {
        let err = std::io::Error::last_os_error();
        ACTIVE.store(false, Ordering::Release);
        // A window that counted itself registered meanwhile registers for real.
        *super::RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner()) = 0;
        let _ = ready.send(Err(format!("RegisterRawInputDevices: {err}")));
        // SAFETY: this thread's timer and window.
        unsafe {
            wm::KillTimer(hwnd, OWNER_TIMER);
            wm::DestroyWindow(hwnd);
        }
        return;
    }
    let _ = ready.send(Ok(()));
    // SAFETY: a zeroed MSG is a valid out value.
    let mut msg: wm::MSG = unsafe { std::mem::zeroed() };
    // SAFETY: the message loop of this thread's window.
    while unsafe { wm::GetMessageW(&mut msg, hwnd, 0, 0) } > 0 {
        if msg.message == wm::WM_TIMER && msg.wParam == OWNER_TIMER {
            if !still_ours(hwnd as usize) {
                break;
            }
            continue;
        }
        // SAFETY: a message this loop just took.
        unsafe { wm::DispatchMessageW(&msg) };
    }
    ACTIVE.store(false, Ordering::Release);
    // The title's window registers again on its next message.
    *super::RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner()) = 0;
    // SAFETY: this thread's timer and window.
    unsafe {
        wm::KillTimer(hwnd, OWNER_TIMER);
        wm::DestroyWindow(hwnd);
    }
}

/// Starts the thread once and waits up to half a second for it to hold
/// the mouse; logs the outcome. Without it the game window reads the mouse.
pub(super) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        match std::thread::Builder::new().name("larp-raw-mouse".into()).spawn(move || run(tx)) {
            Ok(_) => match rx.recv_timeout(std::time::Duration::from_millis(500)) {
                Ok(Ok(())) => tracing::info!(
                    "mouse: raw input read on its own thread (mouse_raw_thread / LARP_MOUSE_RAW_THREAD)"
                ),
                Ok(Err(why)) => tracing::warn!(why, "mouse: no raw-input thread; the game window reads the mouse"),
                Err(_) => tracing::warn!("mouse: the raw-input thread did not start in time; the game window reads the mouse"),
            },
            Err(e) => tracing::warn!(error = %e, "mouse: no raw-input thread; the game window reads the mouse"),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{MouseOwner, mouse_owner};

    #[test]
    fn the_mouse_owner_is_read_from_the_mouse_entry_only() {
        let ours = 0x1234;
        assert_eq!(mouse_owner(&[], ours), MouseOwner::Unregistered);
        assert_eq!(mouse_owner(&[(0x01, 0x06, ours)], ours), MouseOwner::Unregistered, "a keyboard is not the mouse");
        assert_eq!(mouse_owner(&[(0x01, 0x06, 0x99), (0x01, 0x02, ours)], ours), MouseOwner::Ours);
        assert_eq!(mouse_owner(&[(0x01, 0x02, 0x99)], ours), MouseOwner::Other(0x99));
        assert_eq!(mouse_owner(&[(0x01, 0x02, 0)], ours), MouseOwner::Other(0));
        assert_eq!(mouse_owner(&[(0x0d, 0x02, ours)], ours), MouseOwner::Unregistered, "another usage page");
    }
}
