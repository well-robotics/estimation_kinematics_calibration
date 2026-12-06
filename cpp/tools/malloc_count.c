/// Counts what a process allocates, preloaded: malloc, calloc, realloc, posix_memalign, aligned_alloc, memalign,
/// valloc, pvalloc and anonymous mmap, each passed on to libc's. A driver (cpp/examples/driver.cpp) resets the count
/// where its loop starts and reads it where it ends; free is not counted, and neither is anything before the reset.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

static atomic_long allocations;
static _Thread_local int inside;

/// Returns the allocations since the last reset.
long legged_allocations(void) { return atomic_load(&allocations); }

/// Starts the count again.
void legged_allocations_reset(void) { atomic_store(&allocations, 0); }

/// dlsym itself may calloc: its calls go to a small aligned arena and are not counted.
static _Alignas(max_align_t) char arena[65536];
static atomic_size_t arena_used;

static int in_arena(const void *p) {
  const uintptr_t addr = (uintptr_t)p;
  const uintptr_t base = (uintptr_t)arena;
  return addr >= base && addr < base + sizeof(arena);
}

static void *from_arena(size_t size) {
  const size_t align = _Alignof(max_align_t) < 16 ? 16 : _Alignof(max_align_t);
  if (size > sizeof(arena) - align) return NULL;
  const size_t n = (size + align - 1) & ~(align - 1);
  size_t used = atomic_load_explicit(&arena_used, memory_order_relaxed);
  for (;;) {
    if (n > sizeof(arena) - used) return NULL;
    if (atomic_compare_exchange_weak_explicit(&arena_used, &used, used + n, memory_order_acq_rel,
                                              memory_order_relaxed)) {
      return arena + used;
    }
  }
}

static void *resolve(_Atomic(void *) *slot, const char *name) {
  void *fn = atomic_load_explicit(slot, memory_order_acquire);
  if (fn) return fn;
  inside = 1;
  fn = dlsym(RTLD_NEXT, name);
  inside = 0;
  if (fn) atomic_store_explicit(slot, fn, memory_order_release);
  return fn;
}

void *malloc(size_t size) {
  static _Atomic(void *) real_malloc;
  if (inside) return from_arena(size);
  void *raw = resolve(&real_malloc, "malloc");
  if (!raw) return NULL;
  void *(*fn)(size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(size);
}

void *calloc(size_t n, size_t size) {
  static _Atomic(void *) real_calloc;
  if (inside) {
    if (size != 0 && n > sizeof(arena) / size) return NULL;
    return from_arena(n * size);
  }
  void *raw = resolve(&real_calloc, "calloc");
  if (!raw) return NULL;
  void *(*fn)(size_t, size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(n, size);
}

void *realloc(void *p, size_t size) {
  static _Atomic(void *) real_realloc;
  if (in_arena(p)) {
    if (size == 0) return NULL;
    void *q = malloc(size);
    if (!q) return NULL;
    const size_t avail = (size_t)((uintptr_t)(arena + sizeof(arena)) - (uintptr_t)p);
    memcpy(q, p, size < avail ? size : avail);
    return q;
  }
  void *raw = resolve(&real_realloc, "realloc");
  if (!raw) return NULL;
  void *(*fn)(void *, size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(p, size);
}

void free(void *p) {
  static _Atomic(void *) real_free;
  if (!p || in_arena(p)) return;
  void *raw = atomic_load_explicit(&real_free, memory_order_acquire);
  if (!raw) {
    if (inside) return;
    raw = resolve(&real_free, "free");
    if (!raw) return;
  }
  void (*fn)(void *);
  memcpy(&fn, &raw, sizeof(fn));
  fn(p);
}

int posix_memalign(void **out, size_t alignment, size_t size) {
  static _Atomic(void *) real_posix_memalign;
  void *raw = resolve(&real_posix_memalign, "posix_memalign");
  if (!raw) return ENOSYS;
  int (*fn)(void **, size_t, size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(out, alignment, size);
}

void *aligned_alloc(size_t alignment, size_t size) {
  static _Atomic(void *) real_aligned_alloc;
  void *raw = resolve(&real_aligned_alloc, "aligned_alloc");
  if (!raw) return NULL;
  void *(*fn)(size_t, size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(alignment, size);
}

void *memalign(size_t alignment, size_t size) {
  static _Atomic(void *) real_memalign;
  void *raw = resolve(&real_memalign, "memalign");
  if (!raw) return NULL;
  void *(*fn)(size_t, size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(alignment, size);
}

void *valloc(size_t size) {
  static _Atomic(void *) real_valloc;
  void *raw = resolve(&real_valloc, "valloc");
  if (!raw) return NULL;
  void *(*fn)(size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(size);
}

void *pvalloc(size_t size) {
  static _Atomic(void *) real_pvalloc;
  void *raw = resolve(&real_pvalloc, "pvalloc");
  if (!raw) return NULL;
  void *(*fn)(size_t);
  memcpy(&fn, &raw, sizeof(fn));
  atomic_fetch_add(&allocations, 1);
  return fn(size);
}

void *mmap(void *address, size_t size, int protection, int flags, int fd, off_t offset) {
  static _Atomic(void *) real_mmap;
  void *raw = resolve(&real_mmap, "mmap");
  if (!raw) return MAP_FAILED;
  void *(*fn)(void *, size_t, int, int, int, off_t);
  memcpy(&fn, &raw, sizeof(fn));
  if (flags & MAP_ANONYMOUS) atomic_fetch_add(&allocations, 1);
  return fn(address, size, protection, flags, fd, offset);
}
