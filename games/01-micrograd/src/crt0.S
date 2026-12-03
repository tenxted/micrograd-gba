@ MICROGRAD GBA startup — ARM boot, copy .data, zero .bss, jump to thumb main.
    .section .header, "ax"
    .arm
    .align 2
    .global _start
_start:
    b       start_vector
    .fill   156, 1, 0
    .ascii  "MICROGRAD   "
    .ascii  "MGVE"
    .ascii  "00"
    .byte   0x96, 0x00, 0x00
    .fill   7, 1, 0
    .byte   0x00, 0x00
    .fill   2, 1, 0

start_vector:
    mov     r0, #0x12
    msr     cpsr_fc, r0
    ldr     sp, =__stack_irq

    mov     r0, #0x1F
    msr     cpsr_fc, r0
    ldr     sp, =__stack_sys

    mov     r0, #0
    ldr     r1, =0x04000208
    strh    r0, [r1]

    ldr     r0, =__data_lma
    ldr     r1, =__data_start
    ldr     r2, =__data_end
1:
    cmp     r1, r2
    bcs     2f
    ldr     r3, [r0], #4
    str     r3, [r1], #4
    b       1b
2:
    ldr     r1, =__bss_start
    ldr     r2, =__bss_end
    mov     r3, #0
3:
    cmp     r1, r2
    bcs     4f
    str     r3, [r1], #4
    b       3b
4:
    ldr     r0, =main
    bx      r0

    .pool
