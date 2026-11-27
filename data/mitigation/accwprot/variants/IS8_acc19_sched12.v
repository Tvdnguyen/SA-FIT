`timescale 1ns/1ps
`default_nettype none
module hw_IS8_acc19_sched12 (
    input wire clk,
    input wire rst,
    input wire in_load,
    input wire [511:0] in_bus,
    input wire [63:0] w_bus,
    output wire [151:0] psum_bus,
    input wire dup,
    input wire chk_en,
    input wire [151:0] ref_bus,
    input wire [7:0] cmp_en,
    input wire err_clr,
    output wire err
);
    sa_is_sched #(.PE_ROWS(8), .PE_COLS(8), .ACC_BITS(19), .RUNG1(1), .RUNG2(1)) u (
        .clk(clk),
        .rst(rst),
        .in_load(in_load),
        .in_bus(in_bus),
        .w_bus(w_bus),
        .psum_bus(psum_bus),
        .dup(dup),
        .chk_en(chk_en),
        .ref_bus(ref_bus),
        .cmp_en(cmp_en),
        .err_clr(err_clr),
        .err(err)
    );
endmodule
`default_nettype wire
