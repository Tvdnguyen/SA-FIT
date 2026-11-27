`timescale 1ns/1ps
`default_nettype none
module hw_alexnet_WS_acc19_tmr_top5 (
    input wire clk,
    input wire rst,
    input wire w_load,
    input wire [511:0] w_bus,
    input wire [63:0] a_bus,
    output wire [151:0] psum_bus,
    input wire rc_load,
    input wire [18:0] rc_min,
    input wire [18:0] rc_max,
    output wire err
);
    sa_ws_p #(.PE_ROWS(8), .PE_COLS(8), .ACC_BITS(19), .KIND(1), .PSET(64'h000000000440008c)) u (
        .clk(clk),
        .rst(rst),
        .w_load(w_load),
        .w_bus(w_bus),
        .a_bus(a_bus),
        .psum_bus(psum_bus),
        .rc_load(rc_load),
        .rc_min(rc_min),
        .rc_max(rc_max),
        .err(err)
    );
endmodule
`default_nettype wire
