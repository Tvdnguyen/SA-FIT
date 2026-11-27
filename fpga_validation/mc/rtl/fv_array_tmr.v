// Systolic arrays of fv_core_tmr: the arrays of fpga_validation/rtl/fv_array.v
// with register-TMR PEs at the positions of HSET.
//
// PE (r, c) is pe_<df>_mfault_tmr when HSET[r*PE_COLS + c] is set and the
// plain pe_<df>_mfault otherwise; wiring, event selection and masks are those
// of fv_array.v, whose fv_masks is compiled with this file and not redefined
// here. inj_copy selects the copy of the struck register in a hardened PE; a
// plain PE has a single copy and ignores it. With HSET = 0 every array is the
// array of fv_array.v.

`timescale 1ns/1ps
`default_nettype none

module fv_sa_ws_tmr #(
    parameter integer PE_ROWS  = 8,
    parameter integer PE_COLS  = 8,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter [PE_ROWS*PE_COLS-1:0] HSET = {(PE_ROWS*PE_COLS){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          w_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     w_bus,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    output wire signed [PE_COLS*ACC_BITS-1:0]            psum_bus,
    input  wire                                          hit,
    input  wire        [7:0]                             inj_r,
    input  wire        [7:0]                             inj_c,
    input  wire        [1:0]                             inj_reg,
    input  wire        [4:0]                             inj_bit,
    input  wire        [1:0]                             inj_copy
);
    wire [IN_BITS-1:0]  m0, m1;
    wire [ACC_BITS-1:0] m2;
    fv_masks #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_masks (
        .inj_reg(inj_reg), .inj_bit(inj_bit), .m0(m0), .m1(m1), .m2(m2));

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
                wire sel = hit && (inj_r == r) && (inj_c == c);
                if (HSET[r*PE_COLS + c]) begin : g_tmr
                    pe_ws_mfault_tmr #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                        .clk(clk),
                        .rst(rst),
                        .w_load(w_load),
                        .w_in   ($signed(w_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                        .a_in   (a_horz[r][c]),
                        .psum_in(psum_vert[r][c]),
                        .a_out  (a_horz[r][c+1]),
                        .psum_out(psum_vert[r+1][c]),
                        .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                        .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}}),
                        .copy(inj_copy)
                    );
                end else begin : g_one
                    pe_ws_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                        .clk(clk),
                        .rst(rst),
                        .w_load(w_load),
                        .w_in   ($signed(w_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                        .a_in   (a_horz[r][c]),
                        .psum_in(psum_vert[r][c]),
                        .a_out  (a_horz[r][c+1]),
                        .psum_out(psum_vert[r+1][c]),
                        .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                        .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}})
                    );
                end
            end
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_out
            assign psum_bus[(c+1)*ACC_BITS-1 -: ACC_BITS] = psum_vert[PE_ROWS][c];
        end
    endgenerate
endmodule


module fv_sa_is_tmr #(
    parameter integer PE_ROWS  = 8,
    parameter integer PE_COLS  = 8,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter [PE_ROWS*PE_COLS-1:0] HSET = {(PE_ROWS*PE_COLS){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          in_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     in_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             w_bus,
    output wire signed [PE_ROWS*ACC_BITS-1:0]            psum_bus,
    input  wire                                          hit,
    input  wire        [7:0]                             inj_r,
    input  wire        [7:0]                             inj_c,
    input  wire        [1:0]                             inj_reg,
    input  wire        [4:0]                             inj_bit,
    input  wire        [1:0]                             inj_copy
);
    wire [IN_BITS-1:0]  m0, m1;
    wire [ACC_BITS-1:0] m2;
    fv_masks #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_masks (
        .inj_reg(inj_reg), .inj_bit(inj_bit), .m0(m0), .m1(m1), .m2(m2));

    wire signed [IN_BITS-1:0]  w_vert   [0:PE_ROWS][0:PE_COLS-1];
    wire signed [ACC_BITS-1:0] psum_horz[0:PE_ROWS-1][0:PE_COLS];

    genvar r, c;
    generate
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_w_in
            assign w_vert[0][c] = $signed(w_bus[(c+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_in
            assign psum_horz[r][0] = {ACC_BITS{1'b0}};
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_col
                wire sel = hit && (inj_r == r) && (inj_c == c);
                if (HSET[r*PE_COLS + c]) begin : g_tmr
                    pe_is_mfault_tmr #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                        .clk(clk),
                        .rst(rst),
                        .in_load(in_load),
                        .in_data ($signed(in_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                        .w_in    (w_vert[r][c]),
                        .psum_in (psum_horz[r][c]),
                        .w_out   (w_vert[r+1][c]),
                        .psum_out(psum_horz[r][c+1]),
                        .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                        .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}}),
                        .copy(inj_copy)
                    );
                end else begin : g_one
                    pe_is_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                        .clk(clk),
                        .rst(rst),
                        .in_load(in_load),
                        .in_data ($signed(in_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                        .w_in    (w_vert[r][c]),
                        .psum_in (psum_horz[r][c]),
                        .w_out   (w_vert[r+1][c]),
                        .psum_out(psum_horz[r][c+1]),
                        .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                        .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}})
                    );
                end
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_out
            assign psum_bus[(r+1)*ACC_BITS-1 -: ACC_BITS] = psum_horz[r][PE_COLS];
        end
    endgenerate
endmodule


module fv_sa_os_tmr #(
    parameter integer PE_ROWS  = 8,
    parameter integer PE_COLS  = 8,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter [PE_ROWS*PE_COLS-1:0] HSET = {(PE_ROWS*PE_COLS){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          clear,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             b_bus,
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus,
    input  wire                                          hit,
    input  wire        [7:0]                             inj_r,
    input  wire        [7:0]                             inj_c,
    input  wire        [1:0]                             inj_reg,
    input  wire        [4:0]                             inj_bit,
    input  wire        [1:0]                             inj_copy
);
    wire [IN_BITS-1:0]  m0, m1;
    wire [ACC_BITS-1:0] m2;
    fv_masks #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_masks (
        .inj_reg(inj_reg), .inj_bit(inj_bit), .m0(m0), .m1(m1), .m2(m2));

    wire signed [IN_BITS-1:0]  a_horz [0:PE_ROWS-1][0:PE_COLS];
    wire signed [IN_BITS-1:0]  b_vert [0:PE_ROWS][0:PE_COLS-1];
    wire signed [ACC_BITS-1:0] psum_pe[0:PE_ROWS-1][0:PE_COLS-1];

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
                wire sel = hit && (inj_r == r) && (inj_c == c);
                if (HSET[r*PE_COLS + c]) begin : g_tmr
                    pe_os_mfault_tmr #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                        .clk(clk),
                        .rst(rst),
                        .clear(clear),
                        .a_in (a_horz[r][c]),
                        .b_in (b_vert[r][c]),
                        .a_out(a_horz[r][c+1]),
                        .b_out(b_vert[r+1][c]),
                        .psum_out(psum_pe[r][c]),
                        .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                        .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}}),
                        .copy(inj_copy)
                    );
                end else begin : g_one
                    pe_os_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                        .clk(clk),
                        .rst(rst),
                        .clear(clear),
                        .a_in (a_horz[r][c]),
                        .b_in (b_vert[r][c]),
                        .a_out(a_horz[r][c+1]),
                        .b_out(b_vert[r+1][c]),
                        .psum_out(psum_pe[r][c]),
                        .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                        .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}})
                    );
                end
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_col
                assign psum_bus[(r*PE_COLS + c + 1)*ACC_BITS-1 -: ACC_BITS] = psum_pe[r][c];
            end
        end
    endgenerate
endmodule

`default_nettype wire
