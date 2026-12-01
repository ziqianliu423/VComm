// Per-node unique hostname shim (LD_PRELOAD) for multi-node NVSHMEM / DeepEP V1.
//
// Why: NVSHMEM's nvshmemu_getHostHash() groups PEs into "same node" purely by
// gethostname(). Tencent H20 containers all report the same hostname
// (e.g. "TENCENT64"), so NVSHMEM treats PEs on different machines as local and
// tries to exchange CUDA VMM handles over local UNIX sockets:
//   IPC failure: Sending data over socket failed: No such file or directory
//   mem_heap.cpp:exchange_heap_memory_handle: Fatal IPC Failure
// NCCL is unaffected because it also hashes /proc/sys/kernel/random/boot_id.
//
// When VCOMM_HOSTNAME_OVERRIDE is set, gethostname()/uname().nodename return it;
// otherwise the real libc implementation is used. No privileges required and the
// real (host/container) hostname is never modified.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>

static const char *vcomm_override(void) {
  const char *f = getenv("VCOMM_HOSTNAME_OVERRIDE");
  return (f && *f) ? f : NULL;
}

int gethostname(char *name, size_t len) {
  const char *f = vcomm_override();
  if (f) {
    size_t n = strlen(f);
    if (n + 1 > len) {
      if (len) {
        memcpy(name, f, len);
      }
      errno = ENAMETOOLONG;
      return -1;
    }
    memcpy(name, f, n + 1);
    return 0;
  }
  static int (*real_gethostname)(char *, size_t) = NULL;
  if (!real_gethostname) {
    real_gethostname = (int (*)(char *, size_t))dlsym(RTLD_NEXT, "gethostname");
  }
  if (!real_gethostname) {
    errno = ENOSYS;
    return -1;
  }
  return real_gethostname(name, len);
}

int uname(struct utsname *buf) {
  static int (*real_uname)(struct utsname *) = NULL;
  if (!real_uname) {
    real_uname = (int (*)(struct utsname *))dlsym(RTLD_NEXT, "uname");
  }
  if (!real_uname) {
    errno = ENOSYS;
    return -1;
  }
  int rc = real_uname(buf);
  const char *f = vcomm_override();
  if (rc == 0 && f) {
    strncpy(buf->nodename, f, sizeof(buf->nodename) - 1);
    buf->nodename[sizeof(buf->nodename) - 1] = '\0';
  }
  return rc;
}
