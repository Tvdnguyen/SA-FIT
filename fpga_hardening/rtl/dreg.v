// A register stored twice; a mismatch between the two copies raises err.
//
// Bit i of DUP duplicates bit i: two flip-flops load the same next value, q
// follows the first, and err is the OR of the per-bit mismatches. An upset in
// either copy shows on err in the cycle it happens, and the controller
// re-executes the tile. DONT_TOUCH keeps the copies apart, as in hreg.

`timescale 1ns/1ps
`default_nettype none

module dreg #(
    parameter integer W   = 8,
    parameter [W-1:0] DUP = {W{1'b1}}
) (
    input  wire         clk,
    input  wire [W-1:0] d,
    output wire [W-1:0] q,
    output wire         err
);

    wire [W-1:0] mis;
    genvar i;
    generate
        for (i = 0; i < W; i = i + 1) begin : g_bit
            if (DUP[i]) begin : g_dmr
                (* dont_touch = "true" *) reg r0 = 1'b0;
                (* dont_touch = "true" *) reg r1 = 1'b0;
                always @(posedge clk) begin
                    r0 <= d[i];
                    r1 <= d[i];
                end
                assign q[i]   = r0;
                assign mis[i] = r0 ^ r1;
            end else begin : g_one
                (* dont_touch = "true" *) reg r = 1'b0;
                always @(posedge clk) r <= d[i];
                assign q[i]   = r;
                assign mis[i] = 1'b0;
            end
        end
    endgenerate
    assign err = |mis;

endmodule

`default_nettype wire
