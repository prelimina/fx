/* SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
 * SPDX-License-Identifier: MIT
 *
 * A stand-in for the simulation engine: the part of its C API that the add-on
 * uses, without a GPU or any physics. A 2 m cube of "liquid" drifts along +x at
 * 0.5 m/s. It exercises everything around the engine: the host process, bakes,
 * playback, checkpoints and Alembic.
 *
 * STUB_ENGINE=limit  initialize fails as past a particle limit
 * STUB_ENGINE=first  a first start: initialize compiles GPU programs for 3 s
 * STUB_ENGINE=crash  the process dies in the first advance
 *
 *   cc -shared -fPIC -o libliquidizer_engine.so tests/stub_engine.c
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define API __declspec(dllexport)
#define SLEEP_MS(ms) Sleep(ms)
#else
#include <unistd.h>
#define API __attribute__((visibility("default")))
#define SLEEP_MS(ms) usleep((ms) * 1000)
#endif

enum { OK = 0, INVALID_STATE = 2, SETUP = 3, RUNTIME = 4, BUFFER_TOO_SMALL = 7 };

typedef struct { double time; int ready; } session;
typedef struct { double time; } state;

typedef struct {
    uint32_t struct_size, frame;
    double time;
    uint32_t vertex_count, index_count;
    float *positions; size_t positions_capacity;
    float *normals; size_t normals_capacity;
    uint32_t *indices; size_t indices_capacity;
    float *velocities; size_t velocities_capacity;
} surface_mesh;

typedef struct {
    uint32_t struct_size, frame;
    double time;
    uint32_t count;
    float *positions; size_t positions_capacity;
    float *velocities; size_t velocities_capacity;
    uint64_t *ids; size_t ids_capacity;
} particle_positions;

static const char *g_code = "", *g_message = "";
static const double STEP = 0.005, SPEED = 0.5;

static int fail(int status, const char *code, const char *message)
{
    g_code = code;
    g_message = message;
    return status;
}

/* fopen for the API's UTF-8 paths. */
static FILE *open_file(const char *path, const char *how)
{
#ifdef _WIN32
    wchar_t wide[1024], wide_how[8];
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, 1024);
    MultiByteToWideChar(CP_UTF8, 0, how, -1, wide_how, 8);
    return _wfopen(wide, wide_how);
#else
    return fopen(path, how);
#endif
}

static int mode(const char *name)
{
    const char *value = getenv("STUB_ENGINE");
    return value && strcmp(value, name) == 0;
}

static uint32_t frame_of(double time) { return (uint32_t)(time / STEP + 0.5); }

API uint32_t prelimina_api_version(void) { return 1; }
API const char *prelimina_version(void) { return "stub"; }
API uint32_t prelimina_max_particles(void) { return 1000000; }
static volatile uint64_t g_compiled;
static int g_stepped;
API int prelimina_first_start(void) { return mode("first") && !g_stepped; }
API void prelimina_compile_progress(uint64_t *finished, uint64_t *requested)
{
    if (finished) *finished = g_compiled;
    if (requested) *requested = g_compiled;
}
API const char *prelimina_last_error_code(void) { return g_code; }
API const char *prelimina_last_error_message(void) { return g_message; }

API int prelimina_session_create_from_json(const char *json, const char *base, const char *solver,
                                           const char *backend, void **out)
{
    (void)base; (void)solver; (void)backend;
    if (!strstr(json, "\"initial_interfaces\""))
        return fail(SETUP, "invalid_setup", "not a setup");
    puts("stub engine: printed on standard output"); /* must not reach the add-on's pipe */
    fflush(stdout);
    *out = calloc(1, sizeof(session));
    return OK;
}

API int prelimina_session_create_from_file(const char *path, const char *solver, const char *backend,
                                           void **out)
{
    FILE *file = open_file(path, "rb");
    if (!file) return fail(SETUP, "setup_file_not_found", "cannot open setup file");
    fseek(file, 0, SEEK_END);
    const long size = ftell(file);
    rewind(file);
    char *json = calloc((size_t)size + 1, 1);
    const size_t read = fread(json, 1, (size_t)size, file);
    fclose(file);
    const int status = read == (size_t)size
        ? prelimina_session_create_from_json(json, "", solver, backend, out)
        : fail(SETUP, "invalid_setup", "cannot read setup file");
    free(json);
    return status;
}

API int prelimina_session_initialize(void *handle)
{
    if (mode("limit"))
        return fail(RUNTIME, "initialize_failed", "2000000 exceeds flip.particles.max_particles");
    while (mode("first") && g_compiled < 500) {
        SLEEP_MS(60);
        g_compiled += 10;
    }
    ((session *)handle)->ready = 1;
    return OK;
}

API int prelimina_session_reset(void *handle) { ((session *)handle)->time = 0.0; return OK; }
API void prelimina_session_destroy(void *handle) { free(handle); }

API int prelimina_session_advance_to(void *handle, double end, uint32_t *steps)
{
    session *s = handle;
    if (!s->ready) return fail(INVALID_STATE, "invalid_state", "not initialized");
    if (end <= s->time) return fail(1, "invalid_advance_time", "end time is not after the current time");
    if (mode("crash")) _exit(3);
    SLEEP_MS(20);
    g_stepped = 1;
    if (steps) *steps = frame_of(end - s->time);
    s->time = end;
    return OK;
}

API int prelimina_session_get_time(void *handle, double *time, double *dt, uint32_t *frame)
{
    const session *s = handle;
    *time = s->time;
    *dt = STEP;
    *frame = frame_of(s->time);
    return OK;
}

static void corner(const session *s, int i, float out[3])
{
    out[0] = (float)((i & 1 ? 1.0 : -1.0) + SPEED * s->time);
    out[1] = i & 2 ? 2.0f : 0.0f;
    out[2] = i & 4 ? 1.0f : -1.0f;
}

API int prelimina_session_get_surface_mesh(void *handle, surface_mesh *m)
{
    static const uint32_t faces[36] = {0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4,
                                       2, 6, 7, 2, 7, 3, 0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6};
    const session *s = handle;
    m->time = s->time;
    m->frame = frame_of(s->time);
    m->vertex_count = 8;
    m->index_count = 36;
    if ((m->positions && m->positions_capacity < 24) || (m->normals && m->normals_capacity < 24)
        || (m->indices && m->indices_capacity < 36) || (m->velocities && m->velocities_capacity < 24))
        return fail(BUFFER_TOO_SMALL, "buffer_too_small", "buffer below count");
    for (int i = 0; i < 8; ++i) {
        const float velocity[3] = {(float)SPEED, 0.0f, 0.0f}, up[3] = {0.0f, 1.0f, 0.0f};
        if (m->positions) corner(s, i, m->positions + 3 * i);
        if (m->normals) memcpy(m->normals + 3 * i, up, sizeof up);
        if (m->velocities) memcpy(m->velocities + 3 * i, velocity, sizeof velocity);
    }
    if (m->indices) memcpy(m->indices, faces, sizeof faces);
    return OK;
}

/* 32 at each corner: a bake takes a particle with fewer neighbours for spray. */
#define PARTICLES 256

API int prelimina_session_get_particle_positions(void *handle, particle_positions *p)
{
    const session *s = handle;
    p->time = s->time;
    p->frame = frame_of(s->time);
    p->count = PARTICLES;
    if ((p->positions && p->positions_capacity < 3 * PARTICLES)
        || (p->velocities && p->velocities_capacity < 3 * PARTICLES) || (p->ids && p->ids_capacity < PARTICLES))
        return fail(BUFFER_TOO_SMALL, "buffer_too_small", "buffer below count");
    for (int i = 0; i < PARTICLES; ++i) {
        const float velocity[3] = {(float)SPEED, 0.0f, 0.0f};
        if (p->positions) corner(s, i, p->positions + 3 * i);
        if (p->velocities) memcpy(p->velocities + 3 * i, velocity, sizeof velocity);
        if (p->ids) p->ids[i] = (uint64_t)i;
    }
    return OK;
}

API int prelimina_session_save_state(void *handle, void **out)
{
    state *saved = malloc(sizeof *saved);
    saved->time = ((session *)handle)->time;
    *out = saved;
    return OK;
}

API int prelimina_session_restore_state(void *handle, const void *saved)
{
    ((session *)handle)->time = ((const state *)saved)->time;
    return OK;
}

API int prelimina_session_close_state_window(void *handle) { (void)handle; return OK; }

API int prelimina_state_info(const void *saved, double *time, uint32_t *frame, size_t *bytes)
{
    *time = ((const state *)saved)->time;
    *frame = frame_of(*time);
    *bytes = sizeof(state);
    return OK;
}

API void prelimina_state_destroy(void *saved) { free(saved); }

API int prelimina_session_write_checkpoint(void *handle, const char *path)
{
    FILE *file = open_file(path, "wb");
    if (!file) return fail(RUNTIME, "checkpoint_failed", "cannot write checkpoint");
    fwrite(&((session *)handle)->time, sizeof(double), 1, file);
    fclose(file);
    return OK;
}

API int prelimina_session_load_checkpoint(void *handle, const char *path)
{
    FILE *file = open_file(path, "rb");
    if (!file) return fail(RUNTIME, "checkpoint_failed", "cannot read checkpoint");
    const size_t read = fread(&((session *)handle)->time, sizeof(double), 1, file);
    fclose(file);
    return read == 1 ? OK : fail(RUNTIME, "checkpoint_failed", "truncated checkpoint");
}
