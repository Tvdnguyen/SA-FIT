// Weight-Stationary systolic array with single-bit fault injection (Gate 11).
//
// Functionally identical to sa_ws.v in golden mode (inject_enable=0).
// All PEs receive the same broadcast inject_* signals; each PE self-selects
// via its hard-coded (PE_R, PE_C) compile-time parameters.
//
// Per proposal §3.1.2: V_fault = V_gold ⊕ (1 << (Bw-1)).
//   - register = 2'b00 (INPUT)   → PE.a_reg's MSB
//   - register = 2'b01 (WEIGHT)  → PE.w_reg's MSB
//   - register = 2'b10 (PSUM)    → PE.psum_reg's MSB
//
// Cycle convention (matches phase1/fault_mapping/routing.py and the
// tb_pe_*_faulty.v testbenches):
//   cycle_idx = 1 at the w_load posedge.
//   cycle_idx = 2 at the first compute posedge.
//   cycle_idx = k+2 at the k-th compute posedge (k = 0, 1, ...).
// The driving testbench advances `cycle_idx` BEFORE each posedge so the
// faulty PE sees the new value on the rising edge.

`timescale 1ns/1ps
`default_nettype none

module sa_ws_faulty #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          w_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     w_bus,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    output wire signed [PE_COLS*ACC_BITS-1:0]            psum_bus,

    // Fault injection control (broadcast to every PE; each PE self-selects).
    input  wire        [31:0]                            cycle_idx,
    input  wire                                          inject_enable,
    input  wire        [31:0]                            inject_cycle,
    input  wire        [15:0]                            inject_pe_r,
    input  wire        [15:0]                            inject_pe_c,
    input  wire        [1:0]                             inject_register
);

    wire signed [IN_BITS-1:0]  a_horz   [0:PE_ROWS-1][0:PE_COLS];
    wire signed [ACC_BITS-1:0] psum_vert[0:PE_ROWS][0:PE_COLS-1];

    genvar r, c;
    generate
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_a_in
            assign a_horz[r][0] = $signed(a_bus[(r+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_in
            assign psum_vert[0][c] = {ACC_BITS{1'b0}};
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_col
                pe_ws_faulty #(
                    .IN_BITS(IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .PE_R(r),
                    .PE_C(c)
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .w_load(w_load),
                    .w_in   ($signed(w_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                    .a_in   (a_horz[r][c]),
                    .psum_in(psum_vert[r][c]),
                    .a_out  (a_horz[r][c+1]),
                    .psum_out(psum_vert[r+1][c]),
                    .cycle_idx(cycle_idx),
                    .inject_enable(inject_enable),
                    .inject_cycle(inject_cycle),
                    .inject_pe_r(inject_pe_r),
                    .inject_pe_c(inject_pe_c),
                    .inject_register(inject_register)
                );
            end
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_out
            assign psum_bus[(c+1)*ACC_BITS-1 -: ACC_BITS] = psum_vert[PE_ROWS][c];
        end
    endgenerate

endmodule

`default_nettype wire
