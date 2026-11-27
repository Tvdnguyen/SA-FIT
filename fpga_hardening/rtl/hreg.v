// A register whose bits are hardened one by one.
//
// Bit i of HARD selects triple modular redundancy for bit i: three flip-flops
// load the same next value and a majority vote drives q[i]. An unselected bit
// is a single flip-flop. Because the next value is computed from q, a held
// value is re-voted every cycle, so an upset in one copy lasts one cycle.
//
// DONT_TOUCH keeps every flip-flop as a fabric cell. Without it the
// synthesizer merges the three copies, which have the same input, and absorbs
// unhardened registers into DSP slices. With it, every variant of an array has
// the same microarchitecture and differs only in its hardened bits.

`timescale 1ns/1ps
`default_nettype none

module hreg #(
    parameter integer W    = 8,
    parameter [W-1:0] HARD = {W{1'b0}}
) (
    input  wire         clk,
    input  wire [W-1:0] d,
    output wire [W-1:0] q
);

    genvar i;
    generate
        for (i = 0; i < W; i = i + 1) begin : g_bit
            if (HARD[i]) begin : g_tmr
                (* dont_touch = "true" *) reg r0 = 1'b0;
                (* dont_touch = "true" *) reg r1 = 1'b0;
                (* dont_touch = "true" *) reg r2 = 1'b0;
                always @(posedge clk) begin
                    r0 <= d[i];
                    r1 <= d[i];
                    r2 <= d[i];
                end
                assign q[i] = (r0 & r1) | (r1 & r2) | (r0 & r2);
            end else begin : g_one
                (* dont_touch = "true" *) reg r = 1'b0;
                always @(posedge clk) r <= d[i];
                assign q[i] = r;
            end
        end
    endgenerate

endmodule

`default_nettype wire
