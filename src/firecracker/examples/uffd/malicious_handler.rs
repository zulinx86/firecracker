// Copyright 2022 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provides functionality for a malicious page fault handler
//! which panics when a page fault occurs.

mod uffd_utils;

use std::fs::File;
use std::os::unix::net::{UnixListener, UnixStream};

use uffd_utils::{Runtime, UffdHandler};

fn main() {
    let mut args = std::env::args();
    let uffd_sock_path = args.nth(1).expect("No socket path given");
    // The snapshot memory file to populate page faults from. A handler started as the memory
    // backend of a boot has none: it only receives the guest memory memfd.
    let mem_file = args
        .next()
        .map(|path| File::open(path).expect("Cannot open memfile"));

    // Get Uffd from UDS. We'll use the uffd to handle PFs for Firecracker.
    let listener = UnixListener::bind(uffd_sock_path).expect("Cannot bind to socket path");
    let (stream, _) = listener.accept().expect("Cannot listen on UDS socket");
    stream
        .set_nonblocking(true)
        .expect("Cannot set non-blocking");

    let (apf_stream, _) = UnixStream::pair().expect("Cannot create APF socket pair");
    let mut runtime = Runtime::new(stream, mem_file, apf_stream);
    runtime.run(
        |uffd_handler: &mut UffdHandler| {
            // Read an event from the userfaultfd.
            let event = uffd_handler
                .read_event()
                .expect("Failed to read uffd_msg")
                .expect("uffd_msg not ready");

            if let userfaultfd::Event::Pagefault { .. } = event {
                panic!("Fear me! I am the malicious page fault handler.")
            }
        },
        |_uffd_handler: &mut UffdHandler, _offset: usize, _len: usize| {},
    );
}
