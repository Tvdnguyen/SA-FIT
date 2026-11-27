// Output-stationary array in which the PEs of PSET carry protection KIND.
//
// Ports and dataflow are those of sa_os_h; PSET, KIND, rc_* and err as in sa_ws_p.
`timescale 1ns/1ps
`default_nettype none

module sa_os_p #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer KIND     = 0,
    parameter [PE_ROWS*PE_COLS-1:0] PSET = {(PE_ROWS*PE_COLS){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          clear,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             b_bus,
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus,
    input  wire                                          rc_load,
    input  wire signed [ACC_BITS-1:0]                    rc_min,
    input  wire signed [ACC_BITS-1:0]                    rc_max,
    output wire                                          err
);

    reg signed [ACC_BITS-1:0] lo = {1'b1, {(ACC_BITS-1){1'b0}}};
    reg signed [ACC_BITS-1:0] hi = {1'b0, {(ACC_BITS-1){1'b1}}};
    always @(posedge clk) if (rc_load) begin lo <= rc_min; hi <= rc_max; end

    wire signed [IN_BITS-1:0]  a_horz [0:PE_ROWS-1][0:PE_COLS];
    wire signed [IN_BITS-1:0]  b_vert [0:PE_ROWS][0:PE_COLS-1];
    wire signed [ACC_BITS-1:0] psum_pe[0:PE_ROWS-1][0:PE_COLS-1];
    wire [PE_ROWS*PE_COLS-1:0] pe_err;

    genvar r, c;
    generate
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_a_in
            assign a_horz[r][0] = $signed(a_bus[(r+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_b_in
            assign b_vert[0][c] = $signed(b_bus[(c+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_col
                pe_os_p #(
                    .IN_BITS (IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .KIND    (PSET[r*PE_COLS + c] ? KIND : 0)
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .clear(clear),
                    .a_in (a_horz[r][c]),
                    .b_in (b_vert[r][c]),
                    .rc_min(lo),
                    .rc_max(hi),
                    .a_out(a_horz[r][c+1]),
                    .b_out(b_vert[r+1][c]),
                    .psum_out(psum_pe[r][c]),
                    .err  (pe_err[r*PE_COLS + c])
                );
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_col
                assign psum_bus[(r*PE_COLS + c + 1)*ACC_BITS-1 -: ACC_BITS] = psum_pe[r][c];
            end
        end
    endgenerate

    reg err_q = 1'b0;
    always @(posedge clk) err_q <= |pe_err;
    assign err = err_q;

endmodule

`default_nettype wire
