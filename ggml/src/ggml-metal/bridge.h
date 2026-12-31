#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default"))) void * les_io_create(void);
__attribute__((visibility("default"))) void les_io_destroy(void * ticket);
__attribute__((visibility("default"))) void les_io_register(void * ticket, void * data);
__attribute__((visibility("default"))) uint64_t les_io_begin(void * ticket);
__attribute__((visibility("default"))) void les_io_signal(void * ticket, uint64_t value);
// Slots whose experts stay in the pages of their file. Each expert gets its own Metal buffer, without a copy.
// The caller makes sure that the GPU is done with a slot before it changes. Null before macOS 15, or past 32 lenders.
__attribute__((visibility("default"))) void * les_lend_create(void * base, size_t stride, int slots);
__attribute__((visibility("default"))) void les_lend_destroy(void * lender);
// Returns once the experts are in memory, with the buffers they replace. Give those back to les_lend_retire after telling the GPU
// to go on: taking an expert out costs as much as lending it.
__attribute__((visibility("default"))) void les_lend_set(void * lender, const int * slots, void * const * experts, int n, void ** replaced);
__attribute__((visibility("default"))) void les_lend_retire(void * lender, void * const * replaced, int n);
__attribute__((visibility("default"))) void les_lend_clear(void * lender);
// Metal reports no error when the GPU reads an expert that was not lent, so check before relying on a slot. Never waits.
__attribute__((visibility("default"))) int les_lend_holds(void * lender, int slot, const void * expert);
// Table of GPU addresses of the slots that hold this tensor, and the tensor's place inside an expert.
// Prompts use the same addresses at another time, with one slot per expert: the number of slots tells them apart.
__attribute__((visibility("default"))) void * les_lend_lookup(const void * data, int slots, size_t * offset);
void * les_io_lookup(void * data, uint64_t * value);
void les_io_encode_wait(void * ticket, uint64_t value, void * command_buffer);
#ifdef __cplusplus
}
#endif
