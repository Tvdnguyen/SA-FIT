`timescale 1ns/1ps
`default_nettype none
module hw_traffic_sign_net_IS_acc19_tmr_top5 (
    input wire clk,
    input wire rst,
    input wire in_load,
    input wire [511:0] in_bus,
    input wire [63:0] w_bus,
    output wire [151:0] psum_bus,
    input wire rc_load,
    input wire [18:0] rc_min,
    input wire [18:0] rc_max,
    output wire err
);
    sa_is_p #(.PE_ROWS(8), .PE_COLS(8), .ACC_BITS(19), .KIND(1), .PSET(64'h000000000000009d)) u (
        .clk(clk),
        .rst(rst),
        .in_load(in_load),
        .in_bus(in_bus),
        .w_bus(w_bus),
        .psum_bus(psum_bus),
        .rc_load(rc_load),
        .rc_min(rc_min),
        .rc_max(rc_max),
        .err(err)
    );
endmodule
`default_nettype wire
