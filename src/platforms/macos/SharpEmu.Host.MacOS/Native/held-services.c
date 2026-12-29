// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Closes the connections to system services that this process made before it confined itself and that its Seatbelt
// profile does not allow.
//
// A profile is asked when a service is looked up, not when a message goes to it. AppKit has long been talking to
// LaunchServices, RunningBoard and the pasteboard when the profile goes on, and with those connections left open the
// confined process could still have another program started. Once they are closed, a new one needs a lookup.
//
// XPC does not list a process's connections, so they are found where they live: in the malloc zones, by class.
// Native code, because no managed code may run while the zones are locked: the collector may need malloc.

#include <CoreFoundation/CoreFoundation.h>
#include <bootstrap.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <objc/runtime.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <xpc/xpc.h>

// libsystem_sandbox; the filter says that the argument is the name of a global service.
int sandbox_check(pid_t process, const char *operation, int type, ...);
extern const int SANDBOX_CHECK_NO_REPORT;
enum { FILTER_GLOBAL_NAME = 2 };

extern const uintptr_t objc_debug_isa_class_mask;

enum { MAXIMUM_CONNECTIONS = 1024, MAXIMUM_OBJECT_BYTES = 4096 };

struct search
{
    uintptr_t connection_class;
    size_t minimum_bytes;
    size_t count;
    bool full;
    void *found[MAXIMUM_CONNECTIONS];
};

// What every os_object begins with (os/object_private.h). The external count is the number of references held from outside
// the library; nobody may take a new one once it has reached zero.
struct os_object
{
    uintptr_t isa;
    int references;
    _Atomic int external_references;
};

// What CFRetain does, except that it leaves an object alone that another thread is giving back right now, where CFRetain
// ends the process.
static bool try_retain(struct os_object *object)
{
    int count = atomic_load_explicit(&object->external_references, memory_order_relaxed);
    while (count > 0)
    {
        if (atomic_compare_exchange_weak_explicit(
                &object->external_references, &count, count + 1, memory_order_relaxed, memory_order_relaxed))
            return true;
    }

    return false;
}

// Whether this system lays its objects out as try_retain expects.
static bool knows_layout(void)
{
    xpc_connection_t sample = xpc_connection_create(NULL, NULL);
    struct os_object *object = (struct os_object *)sample;
    int before = atomic_load(&object->external_references);
    CFRetain(sample);
    int retained = atomic_load(&object->external_references);
    CFRelease(sample);
    bool known = before == 1 && retained == 2 && atomic_load(&object->external_references) == 1 &&
        (object->isa & objc_debug_isa_class_mask) == (uintptr_t)objc_getClass("OS_xpc_connection");
    xpc_connection_set_event_handler(sample, ^(xpc_object_t event) { (void)event; });
    xpc_connection_resume(sample);
    xpc_connection_cancel(sample);
    CFRelease(sample);
    return known;
}

static bool is_denied(const char *service)
{
    return sandbox_check(getpid(), "mach-lookup", FILTER_GLOBAL_NAME | SANDBOX_CHECK_NO_REPORT, service) != 0;
}

static kern_return_t read_own_memory(task_t task, vm_address_t address, vm_size_t size, void **local)
{
    (void)task;
    (void)size;
    *local = (void *)address;
    return KERN_SUCCESS;
}

static void record_connections(task_t task, void *context, unsigned type, vm_range_t *ranges, unsigned count)
{
    (void)task;
    (void)type;
    struct search *search = context;
    for (unsigned index = 0; index < count; index++)
    {
        if (ranges[index].size < search->minimum_bytes || ranges[index].size > MAXIMUM_OBJECT_BYTES)
            continue;
        struct os_object *object = (struct os_object *)ranges[index].address;
        if ((object->isa & objc_debug_isa_class_mask) != search->connection_class)
            continue;
        if (search->count == MAXIMUM_CONNECTIONS)
        {
            search->full = true;
            return;
        }

        // Held while the zone is locked, so that it cannot be freed before it is looked at.
        if (try_retain(object))
            search->found[search->count++] = object;
    }
}

// The one denied service AppKit's frameworks talk to over a plain Mach port. Looked up before the profile goes on, which
// gives the name the port already has in this process.
static const char *const core_services = "com.apple.CoreServices.coreservicesd";
static mach_port_t core_services_port = MACH_PORT_NULL;

__attribute__((visibility("default"))) void sharpemu_sandbox_before_confine(void)
{
    if (bootstrap_look_up(bootstrap_port, core_services, &core_services_port) != KERN_SUCCESS)
        core_services_port = MACH_PORT_NULL;
}

// Call once the profile is on. Returns how many connections were closed and writes their names, separated by blanks;
// -1 means that some may have been missed.
__attribute__((visibility("default"))) int sharpemu_sandbox_close_denied_services(char *names, size_t capacity)
{
    static struct search search;
    names[0] = 0;
    Class connection = objc_getClass("OS_xpc_connection");
    vm_address_t *zones = NULL;
    unsigned zone_count = 0;
    if (connection == Nil || !knows_layout() ||
        malloc_get_all_zones(mach_task_self(), read_own_memory, &zones, &zone_count) != KERN_SUCCESS)
        return -1;

    search.connection_class = (uintptr_t)connection;
    search.minimum_bytes = class_getInstanceSize(connection);
    search.count = 0;
    search.full = false;
    for (unsigned index = 0; index < zone_count; index++)
    {
        malloc_zone_t *zone = (malloc_zone_t *)zones[index];
        if (zone->introspect == NULL || zone->introspect->enumerator == NULL)
            continue;
        zone->introspect->force_lock(zone);
        kern_return_t result = zone->introspect->enumerator(
            mach_task_self(), &search, MALLOC_PTR_IN_USE_RANGE_TYPE, (vm_address_t)zone, read_own_memory, record_connections);
        zone->introspect->force_unlock(zone);
        if (result != KERN_SUCCESS)
            search.full = true;
    }

    int closed = 0;
    for (size_t index = 0; index < search.count; index++)
    {
        xpc_connection_t held = search.found[index];
        const char *service = xpc_connection_get_name(held);
        if (service != NULL && is_denied(service))
        {
            xpc_connection_cancel(held);
            closed++;
            strlcat(names, names[0] ? " " : "", capacity);
            strlcat(names, service, capacity);
        }

        CFRelease(held);
    }

    if (core_services_port != MACH_PORT_NULL && is_denied(core_services))
    {
        mach_port_urefs_t references = 0;
        if (mach_port_get_refs(mach_task_self(), core_services_port, MACH_PORT_RIGHT_SEND, &references) == KERN_SUCCESS && references > 0 &&
            mach_port_mod_refs(mach_task_self(), core_services_port, MACH_PORT_RIGHT_SEND, -(mach_port_delta_t)references) == KERN_SUCCESS)
        {
            // Whoever still has the name gets an error, never a port that was made later and got the same name.
            mach_port_allocate_name(mach_task_self(), MACH_PORT_RIGHT_DEAD_NAME, core_services_port);
            closed++;
            strlcat(names, names[0] ? " " : "", capacity);
            strlcat(names, core_services, capacity);
        }
    }

    return search.full ? -1 : closed;
}
