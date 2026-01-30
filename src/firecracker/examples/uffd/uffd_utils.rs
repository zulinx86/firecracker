// Copyright 2022 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::undocumented_unsafe_blocks,
    clippy::ptr_as_ptr,
    clippy::cast_possible_wrap,
    // Not everything is used by both binaries
    dead_code
)]

mod userfault_bitmap;

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Write};
use std::num::NonZero;
use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd};
use std::os::unix::net::UnixStream;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Deserializer, StreamDeserializer};
use userfaultfd::{Error, Event, Uffd};
use vmm_sys_util::sock_ctrl_msg::ScmSocket;

use crate::uffd_utils::userfault_bitmap::UserfaultBitmap;

// This is the same with the one used in src/vmm.
/// This describes the mapping between Firecracker base virtual address and offset in the
/// buffer or file backend for a guest memory region. It is used to tell an external
/// process/thread where to populate the guest memory data for this range.
///
/// E.g. Guest memory contents for a region of `size` bytes can be found in the backend
/// at `offset` bytes from the beginning, and should be copied/populated into `base_host_address`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuestRegionMapping {
    /// Base host virtual address where the guest memory contents for this region
    /// should be copied/populated.
    pub base_host_virt_addr: u64,
    /// Region size.
    pub size: usize,
    /// Offset in the backend file/buffer where the region contents are.
    pub offset: u64,
    /// The configured page size for this memory region.
    pub page_size: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FaultRequest {
    /// vCPU that encountered the fault
    pub vcpu: u32,
    /// Offset in guest_memfd where the fault occured
    pub offset: u64,
    /// Flags
    pub flags: u64,
    /// Async PF token
    pub token: Option<u32>,
}

impl FaultRequest {
    pub fn into_reply(self, len: u64) -> FaultReply {
        FaultReply {
            vcpu: Some(self.vcpu),
            offset: self.offset,
            len,
            flags: self.flags,
            token: self.token,
            zero: false,
        }
    }
}

/// FaultReply
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FaultReply {
    /// vCPU that encountered the fault, from `FaultRequest` (if present, otherwise 0)
    pub vcpu: Option<u32>,
    /// Offset in guest_memfd where population started
    pub offset: u64,
    /// Length of populated area
    pub len: u64,
    /// Flags, must be copied from `FaultRequest`, otherwise 0
    pub flags: u64,
    /// Async PF token, must be copied from `FaultRequest`, otherwise None
    pub token: Option<u32>,
    /// Whether the populated pages are zero pages
    pub zero: bool,
}

/// UffdMsgFromFirecracker
#[derive(Serialize, Deserialize, Debug)]
#[serde(untagged)]
pub enum UffdMsgFromFirecracker {
    /// Mappings
    Mappings(Vec<GuestRegionMapping>),
    /// FaultReq
    FaultReq(FaultRequest),
}

/// UffdMsgToFirecracker
#[derive(Serialize, Deserialize, Debug)]
#[serde(untagged)]
pub enum UffdMsgToFirecracker {
    /// FaultRep
    FaultRep(FaultReply),
}

impl GuestRegionMapping {
    fn contains(&self, fault_page_addr: u64) -> bool {
        fault_page_addr >= self.base_host_virt_addr
            && fault_page_addr < self.base_host_virt_addr + self.size as u64
    }
}

#[derive(Debug)]
pub struct UffdHandler {
    pub mem_regions: Vec<GuestRegionMapping>,
    pub page_size: usize,
    backing_buffer: *const u8,
    pub uffd: Uffd,
    pub guest_memfd: Option<File>,
    pub guest_memfd_addr: Option<*mut u8>,
    pub userfault_bitmap: Option<UserfaultBitmap>,
}

impl UffdHandler {
    fn try_get_mappings_and_files(
        stream: &UnixStream,
    ) -> Result<(String, Vec<File>), std::io::Error> {
        let mut message_buf = vec![0u8; 1024];
        // Firecracker sends up to three fds, see `Runtime::construct_handler`.
        let mut fds = [-1; 3];
        let mut iovecs = [libc::iovec {
            iov_base: message_buf.as_mut_ptr().cast::<c_void>(),
            iov_len: message_buf.len(),
        }];
        // SAFETY: `iovecs` points into `message_buf`, which outlives the call.
        let (bytes_read, fd_count) = unsafe { stream.recv_with_fds(&mut iovecs, &mut fds)? };
        message_buf.resize(bytes_read, 0);
        let files = fds[..fd_count]
            .iter()
            // SAFETY: the kernel just installed these fds; nobody else owns them.
            .map(|&fd| unsafe { File::from_raw_fd(fd) })
            .collect();

        // We do not expect to receive non-UTF-8 data from Firecracker, so this is probably
        // an error we can't recover from. Just immediately abort
        let body = String::from_utf8(message_buf.clone()).unwrap_or_else(|_| {
            panic!(
                "Received body is not a utf-8 valid string. Raw bytes received: {message_buf:#?}"
            )
        });
        Ok((body, files))
    }

    fn get_mappings_and_files(stream: &UnixStream) -> (String, Vec<File>) {
        // Sometimes, reading from the stream succeeds but we don't receive any
        // descriptor. We don't really have a good understanding why this is
        // happening, but let's try to be a bit more robust and retry a few times
        // before we declare defeat.
        for _ in 1..=5 {
            match Self::try_get_mappings_and_files(stream) {
                Ok((body, files)) if !files.is_empty() => {
                    return (body, files);
                }
                Ok((body, _)) => {
                    println!(
                        "Didn't receive any fd over socket. We received: '{body}'. Retrying..."
                    );
                }
                Err(err) => {
                    println!("Could not get fds and mapping from Firecracker: {err}. Retrying...");
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        panic!("Could not get fds and mappings after 5 retries");
    }

    fn mmap_helper(len: libc::size_t, fd: libc::c_int) -> *mut libc::c_void {
        // SAFETY: `mmap` is a safe function to call with valid parameters.
        let ret = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        assert_ne!(ret, libc::MAP_FAILED);

        ret
    }

    pub fn from_mappings(
        mappings: Vec<GuestRegionMapping>,
        uffd: File,
        guest_memfd: Option<File>,
        userfault_bitmap_memfd: Option<File>,
        backing_buffer: *const u8,
        size: usize,
    ) -> Self {
        let memsize: usize = mappings.iter().map(|r| r.size).sum();
        // Page size is the same for all memory regions, so just grab the first one
        let first_mapping = mappings.first().unwrap_or_else(|| {
            panic!(
                "Cannot get the first mapping. Mappings size is {}.",
                mappings.len()
            )
        });
        let page_size = first_mapping.page_size;

        // Make sure memory size matches backing data size.
        assert_eq!(memsize, size);
        assert!(page_size.is_power_of_two());

        let uffd = unsafe { Uffd::from_raw_fd(uffd.into_raw_fd()) };

        match (&guest_memfd, &userfault_bitmap_memfd) {
            (Some(guestmem_file), Some(bitmap_file)) => {
                let guest_memfd_addr =
                    Some(Self::mmap_helper(size, guestmem_file.as_raw_fd()) as *mut u8);

                let bitmap_ptr = Self::mmap_helper(size, bitmap_file.as_raw_fd()) as *mut AtomicU64;

                // SAFETY: The bitmap pointer is valid and the size is correct.
                let userfault_bitmap = Some(unsafe {
                    UserfaultBitmap::new(bitmap_ptr, memsize, NonZero::new(page_size).unwrap())
                });

                Self {
                    mem_regions: mappings,
                    page_size,
                    backing_buffer,
                    uffd,
                    guest_memfd,
                    guest_memfd_addr,
                    userfault_bitmap,
                }
            }
            (None, None) => Self {
                mem_regions: mappings,
                page_size,
                backing_buffer,
                uffd,
                guest_memfd: None,
                guest_memfd_addr: None,
                userfault_bitmap: None,
            },
            (_, _) => {
                panic!(
                    "Only both guest_memfd and userfault_bitmap_memfd can be set at the same time."
                );
            }
        }
    }

    pub fn read_event(&mut self) -> Result<Option<Event>, Error> {
        self.uffd.read_event()
    }

    pub fn unregister_range(&mut self, start: *mut c_void, end: *mut c_void) {
        assert!(
            (start as usize).is_multiple_of(self.page_size)
                && (end as usize).is_multiple_of(self.page_size)
                && end > start
        );
        // SAFETY: start and end are valid and provided by UFFD
        let len = unsafe { end.offset_from_unsigned(start) };
        self.uffd
            .unregister(start, len)
            .expect("range should be valid");
    }

    pub fn addr_to_offset(&self, addr: *mut u8) -> u64 {
        let addr = addr as u64;
        for region in &self.mem_regions {
            if region.contains(addr) {
                return addr - region.base_host_virt_addr + region.offset;
            }
        }

        panic!(
            "Could not find addr: {:#x} within guest region mappings.",
            addr
        );
    }

    pub fn serve_pf(&mut self, addr: *mut u8, len: usize) -> bool {
        // Find the start of the page that the current faulting address belongs to.
        let dst = (addr as usize & !(self.page_size - 1)) as *mut libc::c_void;
        let fault_page_addr = dst as u64;

        for region in self.mem_regions.iter() {
            if region.contains(fault_page_addr) {
                return self.populate_from_file(&region.clone(), fault_page_addr, len);
            }
        }

        panic!(
            "Could not find addr: {:?} within guest region mappings.",
            addr
        );
    }

    pub fn size(&self) -> usize {
        self.mem_regions.iter().map(|r| r.size).sum()
    }

    pub fn populate_via_write(&mut self, offset: usize, len: usize) -> usize {
        // man 2 write:
        //
        //    On Linux, write() (and similar system calls) will transfer at most
        //    0x7ffff000 (2,147,479,552) bytes, returning the number of bytes
        //    actually transferred.  (This is true on both 32-bit and 64-bit
        //    systems.)
        const MAX_WRITE_LEN: usize = 2_147_479_552;

        assert!(
            offset.checked_add(len).unwrap() <= self.size(),
            "{} + {} >= {}",
            offset,
            len,
            self.size()
        );

        let mut total_written = 0;
        let mut pos = 0;

        while pos < len {
            let src = unsafe { self.backing_buffer.add(offset + pos) };
            let len_to_write = (len - pos).min(MAX_WRITE_LEN);
            let bytes_written = unsafe {
                libc::pwrite64(
                    self.guest_memfd.as_ref().unwrap().as_raw_fd(),
                    src.cast(),
                    len_to_write,
                    (offset + pos) as libc::off64_t,
                )
            };

            let bytes_written = match bytes_written {
                -1 if vmm_sys_util::errno::Error::last().errno() == libc::EEXIST => {
                    // write() syscall returns -1 with EEXIST when the direct map PTE for the page
                    // has already been removed, indicating the page has been populated. Reset the
                    // corresponding bit in the userfault bitmap to suppress further KVM userfaults
                    // for that page and skip the page.
                    self.userfault_bitmap
                        .as_mut()
                        .unwrap()
                        .reset_addr_range(offset + pos, self.page_size);
                    pos += self.page_size;
                    0
                }
                written @ 0.. => {
                    if (written as usize) < len_to_write {
                        // write() syscall wrote less bytes than we requested when the direct map
                        // PTE for the page has already been removed,
                        // indicating a page has been populated. Reset the
                        // corresponding bit in the userfault bitmap to
                        // suppress further KVM userfaults for that page and
                        // skip the page.
                        self.userfault_bitmap.as_mut().unwrap().reset_addr_range(
                            offset + pos + bytes_written as usize,
                            self.page_size,
                        );
                        pos += self.page_size;
                    }
                    written as usize
                }
                _ => panic!("{:?}", std::io::Error::last_os_error()),
            };

            self.userfault_bitmap
                .as_mut()
                .unwrap()
                .reset_addr_range(offset + pos, bytes_written);

            total_written += bytes_written;
            pos += bytes_written;
        }

        total_written
    }

    fn populate_via_uffdio_copy(&self, src: *const u8, dst: u64, len: usize) -> bool {
        unsafe {
            match self.uffd.copy(src.cast(), dst as *mut _, len, true) {
                // Make sure the UFFD copied some bytes.
                Ok(value) => assert!(value > 0),
                // Catch EAGAIN errors, which occur when a `remove` event lands in the UFFD
                // queue while we're processing `pagefault` events.
                // The weird cast is because the `bytes_copied` field is based on the
                // `uffdio_copy->copy` field, which is a signed 64 bit integer, and if something
                // goes wrong, it gets set to a -errno code. However, uffd-rs always casts this
                // value to an unsigned `usize`, which scrambled the errno.
                Err(Error::PartiallyCopied(bytes_copied))
                    if bytes_copied == 0 || bytes_copied == (-libc::EAGAIN) as usize =>
                {
                    return false;
                }
                Err(Error::CopyFailed(errno))
                    if std::io::Error::from(errno).raw_os_error().unwrap() == libc::EEXIST => {}
                Err(e) => {
                    panic!("Uffd copy failed: {e:?}");
                }
            }
        };

        true
    }

    fn populate_via_memcpy(&mut self, src: *const u8, dst: u64, offset: usize, len: usize) -> bool {
        let dst_memcpy = unsafe {
            self.guest_memfd_addr
                .expect("no guest_memfd addr")
                .add(offset)
        };

        unsafe {
            std::ptr::copy_nonoverlapping(src, dst_memcpy, len);
        }

        self.userfault_bitmap
            .as_mut()
            .unwrap()
            .reset_addr_range(offset, len);

        self.uffd
            .r#continue(dst as _, len, true)
            .expect("uffd_continue");

        true
    }

    fn populate_from_file(&mut self, region: &GuestRegionMapping, dst: u64, len: usize) -> bool {
        let offset = (region.offset + dst - region.base_host_virt_addr) as usize;
        let src = unsafe { self.backing_buffer.add(offset) };

        match self.guest_memfd {
            Some(_) => self.populate_via_memcpy(src, dst, offset, len),
            None => self.populate_via_uffdio_copy(src, dst, len),
        }
    }

    fn zero_out(&mut self, addr: u64) -> bool {
        match unsafe { self.uffd.zeropage(addr as *mut _, self.page_size, true) } {
            Ok(_) => true,
            Err(Error::ZeropageFailed(error)) if error as i32 == libc::EAGAIN => false,
            r => panic!("Unexpected zeropage result: {:?}", r),
        }
    }
}

/// Whether `file` is the guest memory memfd rather than a userfaultfd. A memfd is a regular
/// file; a userfaultfd is an anonymous inode, which has no file type.
fn is_memfd(file: &File) -> bool {
    file.metadata().is_ok_and(|meta| meta.is_file())
}

struct UffdMsgIterator {
    stream: UnixStream,
    buffer: Vec<u8>,
    current_pos: usize,
}

impl Iterator for UffdMsgIterator {
    type Item = FaultRequest;

    fn next(&mut self) -> Option<Self::Item> {
        match self.stream.read(&mut self.buffer[self.current_pos..]) {
            Ok(bytes_read) => self.current_pos += bytes_read,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                // Continue with existing buffer data
            }
            Err(e) => panic!("Failed to read from stream: {}", e,),
        }

        if self.current_pos == 0 {
            return None;
        }

        let str_slice = std::str::from_utf8(&self.buffer[..self.current_pos]).unwrap();
        let mut stream: StreamDeserializer<_, Self::Item> =
            Deserializer::from_str(str_slice).into_iter();

        match stream.next()? {
            Ok(value) => {
                let consumed = stream.byte_offset();
                self.buffer.copy_within(consumed..self.current_pos, 0);
                self.current_pos -= consumed;
                Some(value)
            }
            Err(e) => panic!(
                "Failed to deserialize JSON message: {}. Error: {}",
                String::from_utf8_lossy(&self.buffer[..self.current_pos]),
                e
            ),
        }
    }
}

impl UffdMsgIterator {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            buffer: vec![0u8; 4096],
            current_pos: 0,
        }
    }
}

#[derive(Debug)]
pub struct Runtime {
    stream: UnixStream,
    /// The snapshot memory file page faults are populated from; none when the handler is the
    /// memory backend of a boot.
    backing_file: Option<File>,
    backing_memory: *mut u8,
    backing_memory_size: usize,
    /// Serves the page faults of a restore. A handler that is the memory backend of a boot has
    /// none: Firecracker sends no uffd then.
    handler: Option<UffdHandler>,
    /// The guest memory memfd, when Firecracker shares it (`SharedMemfd` on restore, or
    /// `machine-config.mem_backend` at boot). These example handlers only hold on to it.
    memfd: Option<File>,
}

impl Runtime {
    pub fn new(stream: UnixStream, backing_file: Option<File>) -> Self {
        let mut backing_memory = ptr::null_mut();
        let mut backing_memory_size = 0;
        if let Some(backing_file) = &backing_file {
            let file_meta = backing_file
                .metadata()
                .expect("can not get backing file metadata");
            backing_memory_size = file_meta.len() as usize;
            // # Safety:
            // File size and fd are valid
            let ret = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    backing_memory_size,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE | libc::MAP_POPULATE,
                    backing_file.as_raw_fd(),
                    0,
                )
            };
            if ret == libc::MAP_FAILED {
                panic!("mmap on backing file failed");
            }
            backing_memory = ret.cast();
        }

        let (handler, memfd) =
            Runtime::construct_handler(&stream, backing_memory, backing_memory_size);

        Self {
            stream,
            backing_file,
            backing_memory,
            backing_memory_size,
            handler,
            memfd,
        }
    }

    fn peer_process_credentials(&self) -> libc::ucred {
        let mut creds: libc::ucred = libc::ucred {
            pid: 0,
            gid: 0,
            uid: 0,
        };
        let mut creds_size = size_of::<libc::ucred>() as u32;
        let ret = unsafe {
            libc::getsockopt(
                self.stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&raw mut creds).cast::<c_void>(),
                &raw mut creds_size,
            )
        };
        if ret != 0 {
            panic!("Failed to get peer process credentials");
        }
        creds
    }

    pub fn install_panic_hook(&self) {
        let peer_creds = self.peer_process_credentials();

        let default_panic_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic_info| {
            let r = unsafe { libc::kill(peer_creds.pid, libc::SIGKILL) };

            if r != 0 {
                eprintln!("Failed to kill Firecracker process from panic hook");
            }

            default_panic_hook(panic_info);
        }));
    }

    pub fn send_fault_reply(&mut self, fault_reply: FaultReply) {
        let reply = UffdMsgToFirecracker::FaultRep(fault_reply);
        let reply_json = serde_json::to_string(&reply).unwrap();
        self.stream.write_all(reply_json.as_bytes()).unwrap();
    }

    /// Receives Firecracker's handshake from `stream`: the memory layout, and the fds that come
    /// with it. Which fds depends on how the microVM was started:
    /// - `[uffd]` on a restore with `backend_type: Uffd`,
    /// - `[uffd, guest_memfd, userfault bitmap memfd]` on such a restore of a secret free
    ///   microVM,
    /// - `[uffd, memfd]` on a restore with `backend_type: SharedMemfd`,
    /// - `[memfd]` on a boot with `machine-config.mem_backend`.
    ///
    /// Returns the handler of the uffd, if there is one, and the guest memory memfd, if
    /// Firecracker shares it.
    pub fn construct_handler(
        stream: &UnixStream,
        backing_memory: *mut u8,
        backing_memory_size: usize,
    ) -> (Option<UffdHandler>, Option<File>) {
        let (body, mut files) = UffdHandler::get_mappings_and_files(stream);

        // Only a secret free microVM comes with three fds.
        let (guest_memfd, userfault_bitmap_memfd) = if files.len() == 3 {
            let userfault_bitmap_memfd = files.pop();
            let guest_memfd = files.pop();
            (guest_memfd, userfault_bitmap_memfd)
        } else {
            (None, None)
        };

        // Otherwise the memfd, when there is one, comes last, and unlike a uffd it is a
        // regular file.
        let mut memfd = None;
        if files.last().is_some_and(is_memfd) {
            let file = files.pop().unwrap();
            let size = file.metadata().expect("cannot stat memfd").len();
            println!("Received guest memory memfd of {size} bytes");
            memfd = Some(file);
        }

        let handler = files.pop().map(|uffd| {
            let mappings =
                serde_json::from_str::<Vec<GuestRegionMapping>>(&body).unwrap_or_else(|_| {
                    panic!("Cannot deserialize memory mappings. Received body: {body}")
                });
            UffdHandler::from_mappings(
                mappings,
                uffd,
                guest_memfd,
                userfault_bitmap_memfd,
                backing_memory,
                backing_memory_size,
            )
        });

        (handler, memfd)
    }

    /// Polls the `UnixStream` and the UFFD fd, if there is one, in a loop.
    /// When stream is polled, the fault requests Firecracker sent are
    /// handled by calling `pf_vcpu_event_dispatch`, and replied to.
    /// When uffd is polled, page fault is handled by
    /// calling `pf_event_dispatch` with corresponding
    /// uffd object passed in.
    pub fn run(
        &mut self,
        pf_event_dispatch: impl Fn(&mut UffdHandler),
        pf_vcpu_event_dispatch: impl Fn(&mut UffdHandler, usize),
    ) {
        let mut pollfds = vec![];

        // Poll the stream for fault requests from Firecracker
        pollfds.push(libc::pollfd {
            fd: self.stream.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        });

        // The memory backend of a boot has no uffd to poll: it only holds on to the memfd.
        if let Some(handler) = &self.handler {
            pollfds.push(libc::pollfd {
                fd: handler.uffd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
        }

        let mut uffd_msg_iter =
            UffdMsgIterator::new(self.stream.try_clone().expect("Failed to clone stream"));

        loop {
            let pollfd_ptr = pollfds.as_mut_ptr();
            let pollfd_size = pollfds.len() as u64;

            // # Safety:
            // Pollfds vector is valid
            let mut nready = unsafe { libc::poll(pollfd_ptr, pollfd_size, -1) };

            if nready == -1 {
                panic!("Could not poll for events!")
            }

            for fd in &pollfds {
                if nready == 0 {
                    break;
                }
                if fd.revents & libc::POLLIN != 0 {
                    nready -= 1;
                    if fd.fd == self.stream.as_raw_fd() {
                        for fault_request in uffd_msg_iter.by_ref() {
                            // Only a restore sends fault requests, and it comes with a uffd.
                            let handler = self
                                .handler
                                .as_mut()
                                .expect("fault request without a uffd to serve");
                            let page_size = handler.page_size;

                            assert!(
                                (fault_request.offset as usize) < handler.size(),
                                "received bogus offset from firecracker"
                            );

                            // Handle one of FaultRequest page faults
                            pf_vcpu_event_dispatch(handler, fault_request.offset as usize);

                            self.send_fault_reply(fault_request.into_reply(page_size as u64));
                        }
                    } else {
                        // Handle one of uffd page faults. The stream aside, only the uffd
                        // is polled.
                        pf_event_dispatch(self.handler.as_mut().expect("no uffd to serve"));
                    }
                }
            }
            // If connection is closed, we can skip the socket from being polled.
            pollfds.retain(|pollfd| pollfd.revents & (libc::POLLRDHUP | libc::POLLHUP) == 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::os::unix::net::UnixListener;

    use vmm_sys_util::eventfd::EventFd;
    use vmm_sys_util::tempdir::TempDir;
    use vmm_sys_util::tempfile::TempFile;

    use super::*;

    unsafe impl Send for Runtime {}

    #[test]
    fn test_runtime() {
        let tmp_dir = TempDir::new().unwrap();
        let dummy_socket_path = tmp_dir.as_path().join("dummy_socket");
        let dummy_socket_path_clone = dummy_socket_path.clone();

        let mut uninit_runtime = Box::new(MaybeUninit::<Runtime>::uninit());
        // We will use this pointer to bypass a bunch of Rust Safety
        // for the sake of convenience.
        let runtime_ptr = uninit_runtime.as_ptr().cast::<Runtime>();

        let runtime_thread = std::thread::spawn(move || {
            let tmp_file = TempFile::new().unwrap();
            tmp_file.as_file().set_len(0x1000).unwrap();
            let dummy_mem_path = tmp_file.as_path();

            let file = File::open(dummy_mem_path).expect("Cannot open memfile");
            let listener =
                UnixListener::bind(dummy_socket_path).expect("Cannot bind to socket path");
            let (stream, _) = listener.accept().expect("Cannot listen on UDS socket");
            // Update runtime with actual runtime
            let runtime = uninit_runtime.write(Runtime::new(stream, Some(file)));
            runtime.run(|_: &mut UffdHandler| {}, |_: &mut UffdHandler, _: usize| {});
        });

        // wait for runtime thread to initialize itself
        std::thread::sleep(std::time::Duration::from_millis(100));

        let stream =
            UnixStream::connect(dummy_socket_path_clone).expect("Cannot connect to the socket");

        #[allow(deprecated)]
        let dummy_memory_region = vec![GuestRegionMapping {
            base_host_virt_addr: 0,
            size: 0x1000,
            offset: 0,
            page_size: 4096,
        }];
        let dummy_memory_region_json = serde_json::to_string(&dummy_memory_region).unwrap();

        // Send the mapping message to the runtime.
        // We expect for the runtime to create a corresponding UffdHandler.
        // An eventfd stands in for the uffd: like a uffd, it is not a regular file.
        let dummy_file = EventFd::new(0).unwrap();
        let dummy_fd = dummy_file.as_raw_fd();
        stream
            .send_with_fd(dummy_memory_region_json.as_bytes(), dummy_fd)
            .unwrap();
        // wait for the runtime thread to process message
        std::thread::sleep(std::time::Duration::from_millis(100));
        unsafe {
            assert_eq!(
                (*runtime_ptr)
                    .handler
                    .as_ref()
                    .expect("no handler for the uffd")
                    .mem_regions
                    .len(),
                dummy_memory_region.len()
            );
        }

        // there is no way to properly stop runtime, so
        // we send a message with an incorrect memory region
        // to cause runtime thread to panic
        #[allow(deprecated)]
        let error_memory_region = vec![GuestRegionMapping {
            base_host_virt_addr: 0,
            size: 0,
            offset: 0,
            page_size: 4096,
        }];
        let error_memory_region_json = serde_json::to_string(&error_memory_region).unwrap();
        stream
            .send_with_fd(error_memory_region_json.as_bytes(), dummy_fd)
            .unwrap();

        runtime_thread.join().unwrap_err();
    }

    /// A handler started without a memory file (for a boot) receives the guest memory memfd
    /// alone, keeps it, and has no uffd to serve.
    #[test]
    fn test_runtime_memfd_only() {
        let tmp_dir = TempDir::new().unwrap();
        let socket_path = tmp_dir.as_path().join("memfd_socket");
        let socket_path_clone = socket_path.clone();

        let runtime_thread = std::thread::spawn(move || {
            let listener = UnixListener::bind(socket_path).expect("Cannot bind to socket path");
            let (stream, _) = listener.accept().expect("Cannot listen on UDS socket");
            Runtime::new(stream, None)
        });
        std::thread::sleep(std::time::Duration::from_millis(100));

        let stream = UnixStream::connect(socket_path_clone).expect("Cannot connect to the socket");
        let regions = vec![GuestRegionMapping {
            base_host_virt_addr: 0,
            size: 0x2000,
            offset: 0,
            page_size: 4096,
        }];
        let regions_json = serde_json::to_string(&regions).unwrap();

        // Stands in for the memfd.
        let memfd = TempFile::new().unwrap();
        memfd.as_file().set_len(0x2000).unwrap();
        stream
            .send_with_fd(regions_json.as_bytes(), memfd.as_file().as_raw_fd())
            .unwrap();

        // The runtime is constructed once the handshake is received.
        let runtime = runtime_thread.join().unwrap();
        assert!(runtime.handler.is_none());
        let received = runtime.memfd.as_ref().expect("memfd not received");
        assert_eq!(received.metadata().unwrap().len(), 0x2000);
    }
}
