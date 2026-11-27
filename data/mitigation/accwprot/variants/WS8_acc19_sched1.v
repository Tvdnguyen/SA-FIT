`timescale 1ns/1ps
`default_nettype none
module hw_WS8_acc19_sched1 (
    input wire clk,
    input wire rst,
    input wire w_load,
    input wire [511:0] w_bus,
    input wire [63:0] a_bus,
    output wire [151:0] psum_bus,
    input wire [151:0] ref_bus,
    input wire [7:0] cmp_en,
    input wire err_clr,
    output wire err
);
    sa_ws_sched #(.PE_ROWS(8), .PE_COLS(8), .ACC_BITS(19)) u (
        .clk(clk),
        .rst(rst),
        .w_load(w_load),
        .w_bus(w_bus),
        .a_bus(a_bus),
        .psum_bus(psum_bus),
        .ref_bus(ref_bus),
        .cmp_en(cmp_en),
        .err_clr(err_clr),
        .err(err)
    );
endmodule
`default_nettype wire
