// Weight-stationary array with the check of the layer redundancy schedule.
//
// The array is sa_ws_p with no protected PE. WS has rung 1 only: its weights
// occupy every PE, so no row is idle for a copy.
//
// RUNG1, a second run of a layer. ref_bus carries the output of the first run,
// read back from the output buffer; one 32-bit comparator per column compares
// it with the drain of the second run on the cycles that cmp_en marks for that
// column. A mismatch sets err, which stays set until err_clr.
`timescale 1ns/1ps
`default_nettype none

module sa_ws_sched #(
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
    input  wire        [PE_COLS*ACC_BITS-1:0]            ref_bus,
    input  wire        [PE_COLS-1:0]                     cmp_en,
    input  wire                                          err_clr,
    output wire                                          err
);

    wire arr_err;
    sa_ws_p #(
        .PE_ROWS (PE_ROWS),
        .PE_COLS (PE_COLS),
        .IN_BITS (IN_BITS),
        .ACC_BITS(ACC_BITS),
        .KIND    (0)
    ) u_arr (
        .clk     (clk),
        .rst     (rst),
        .w_load  (w_load),
        .w_bus   (w_bus),
        .a_bus   (a_bus),
        .psum_bus(psum_bus),
        .rc_load (1'b0),
        .rc_min  ({ACC_BITS{1'b0}}),
        .rc_max  ({ACC_BITS{1'b0}}),
        .err     (arr_err)
    );

    wire [PE_COLS-1:0] col_mis;
    genvar c;
    generate
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_cmp
            assign col_mis[c] = cmp_en[c] &&
                (psum_bus[(c+1)*ACC_BITS-1 -: ACC_BITS] != ref_bus[(c+1)*ACC_BITS-1 -: ACC_BITS]);
        end
    endgenerate

    reg err_q = 1'b0;
    always @(posedge clk) err_q <= err_clr ? 1'b0 : (err_q | (|col_mis));
    assign err = err_q;

endmodule

`default_nettype wire
