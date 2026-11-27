// Range check on the accumulator values that leave the array.
//
// An upset in an accumulator bit above the clean range of a layer leaves a value
// that layer never produces. The check flags it where the value reaches the
// requantizer, outside the PE array, and the controller recomputes the tile;
// the PEs themselves are not changed.
//
//   KIND 0  sign extension: every bit whose cfg_a mask bit is set must equal the
//           sign bit (mask bits B-1..ACC_BITS-2 for a B-bit clean range)
//   KIND 1  one [cfg_a, cfg_b] signed pair for the layer, shared by every lane
//   KIND 2  one {hi, lo} signed pair per lane, loaded with the tile
//
// The bounds are registers loaded by cfg_load; flag is registered, one cycle
// after the lane values it judges, and only when en is high.

`timescale 1ns/1ps
`default_nettype none

module range_check #(
    parameter integer LANES    = 16,
    parameter integer ACC_BITS = 32,
    parameter integer KIND     = 0
) (
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          en,
    input  wire                          cfg_load,
    input  wire [ACC_BITS-1:0]           cfg_a,
    input  wire [ACC_BITS-1:0]           cfg_b,
    input  wire [LANES*2*ACC_BITS-1:0]   cfg_lane,
    input  wire [LANES*ACC_BITS-1:0]     x_bus,
    output reg                           flag
);

    reg  [ACC_BITS-1:0]         a_q;
    reg  [ACC_BITS-1:0]         b_q;
    wire [LANES*2*ACC_BITS-1:0] lane_bounds;
    wire [LANES-1:0]            bad;

    always @(posedge clk) begin
        if (rst) begin
            a_q <= {ACC_BITS{1'b0}};
            b_q <= {ACC_BITS{1'b0}};
        end else if (cfg_load) begin
            a_q <= cfg_a;
            b_q <= cfg_b;
        end
    end

    genvar i;
    generate
        if (KIND == 2) begin : g_lane_regs
            reg [LANES*2*ACC_BITS-1:0] lane_q;
            always @(posedge clk) begin
                if (rst)           lane_q <= {(LANES*2*ACC_BITS){1'b0}};
                else if (cfg_load) lane_q <= cfg_lane;
            end
            assign lane_bounds = lane_q;
        end else begin : g_no_lane_regs
            assign lane_bounds = {(LANES*2*ACC_BITS){1'b0}};
        end

        for (i = 0; i < LANES; i = i + 1) begin : g_lane
            wire signed [ACC_BITS-1:0] x  = x_bus[i*ACC_BITS +: ACC_BITS];
            wire signed [ACC_BITS-1:0] lo = lane_bounds[i*2*ACC_BITS +: ACC_BITS];
            wire signed [ACC_BITS-1:0] hi = lane_bounds[i*2*ACC_BITS + ACC_BITS +: ACC_BITS];
            if (KIND == 0) begin : g_signext
                assign bad[i] = |((x ^ {ACC_BITS{x[ACC_BITS-1]}}) & a_q);
            end else if (KIND == 1) begin : g_layer
                assign bad[i] = (x < $signed(a_q)) || (x > $signed(b_q));
            end else begin : g_chan
                assign bad[i] = (x < lo) || (x > hi);
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) flag <= 1'b0;
        else     flag <= en & (|bad);
    end

endmodule

`default_nettype wire
