use std::num::NonZeroU32;
use std::ptr::NonNull;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, XcbDisplayHandle, XcbWindowHandle, XlibDisplayHandle,
    XlibWindowHandle,
};
use x11rb::connection::Connection;
use x11rb::errors::ReplyError;
use x11rb::protocol::xproto::ConnectionExt;
use x11rb::xcb_ffi::{XCBConnection, load_libxcb};

use super::RawWindow;

pub(super) fn build_raw_window(
    window_handle: isize,
    display_handle: Option<usize>,
) -> PyResult<RawWindow> {
    let window = u32::try_from(window_handle)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(|| PyValueError::new_err("window_handle must be a nonzero X11 Window ID"))?;

    if let Some(display_handle) = display_handle {
        let display =
            NonNull::new(display_handle as *mut x11_dl::xlib::Display).ok_or_else(|| {
                PyValueError::new_err("display_handle must be a non-null Xlib Display pointer")
            })?;
        let xlib = x11_dl::xlib::Xlib::open()
            .map_err(|error| PyRuntimeError::new_err(format!("Could not load Xlib: {error}")))?;
        // SAFETY: The caller supplies a live Xlib connection from the host toolkit
        // and keeps it alive until the renderer is disposed.
        let screen = unsafe { (xlib.XDefaultScreen)(display.as_ptr()) };
        return Ok(RawWindow {
            raw_window: RawWindowHandle::Xlib(XlibWindowHandle::new(window.get().into())),
            raw_display: RawDisplayHandle::Xlib(XlibDisplayHandle::new(
                Some(display.cast()),
                screen,
            )),
            _x11_connection: None,
        });
    }

    // The host toolkit may already be using Xlib. A separate XCB connection
    // does not require calling XInitThreads after the toolkit has started.
    load_libxcb()
        .map_err(|error| PyRuntimeError::new_err(format!("Could not load libxcb: {error}")))?;
    let (connection, _) = XCBConnection::connect(None).map_err(|error| {
        PyRuntimeError::new_err(format!(
            "Could not connect to the X11 server using DISPLAY: {error}"
        ))
    })?;
    let tree = connection
        .query_tree(window.get())
        .map_err(|error| {
            PyRuntimeError::new_err(format!("Could not query the X11 window: {error}"))
        })?
        .reply()
        .map_err(|error| match error {
            ReplyError::X11Error(_) => PyValueError::new_err(format!(
                "window_handle is not an X11 window on the server selected by DISPLAY: {error}"
            )),
            _ => PyRuntimeError::new_err(format!("Could not query the X11 window: {error}")),
        })?;
    let screen = connection
        .setup()
        .roots
        .iter()
        .position(|screen| screen.root == tree.root)
        .and_then(|screen| i32::try_from(screen).ok())
        .ok_or_else(|| PyRuntimeError::new_err("Could not determine the X11 window's screen"))?;
    let raw_connection = NonNull::new(connection.get_raw_xcb_connection())
        .ok_or_else(|| PyRuntimeError::new_err("X11 connection has no native XCB handle"))?;

    Ok(RawWindow {
        raw_window: RawWindowHandle::Xcb(XcbWindowHandle::new(window)),
        raw_display: RawDisplayHandle::Xcb(XcbDisplayHandle::new(Some(raw_connection), screen)),
        _x11_connection: Some(connection),
    })
}
