// Gate 1 testbench for the WS PE.
//
// Drives a hand-picked sequence of (w_load, w_in, a_in, psum_in) and prints
// "STEP <n> a_out=<v> psum_out=<v>" lines to stdout after each posedge clk.
// The accompanying pytest parses these lines and compares against expected
// values derived by hand.

`timescale 1ns/1ps

module tb_pe_ws;

    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                            clk;
    reg                            rst;
    reg                            w_load;
    reg  signed [IN_BITS-1:0]      w_in;
    reg  signed [IN_BITS-1:0]      a_in;
    reg  signed [ACC_BITS-1:0]     psum_in;
    wire signed [IN_BITS-1:0]      a_out;
    wire signed [ACC_BITS-1:0]     psum_out;

    integer step;

    pe_ws #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) dut (
        .clk(clk), .rst(rst),
        .w_load(w_load), .w_in(w_in),
        .a_in(a_in), .psum_in(psum_in),
        .a_out(a_out), .psum_out(psum_out)
    );

    // 10ns clock
    always #5 clk = ~clk;

    task drive_and_check;
        input        next_w_load;
        input signed [IN_BITS-1:0]  next_w_in;
        input signed [IN_BITS-1:0]  next_a_in;
        input signed [ACC_BITS-1:0] next_psum_in;
        begin
            w_load  = next_w_load;
            w_in    = next_w_in;
            a_in    = next_a_in;
            psum_in = next_psum_in;
            @(posedge clk); #1;
            step = step + 1;
            $display("STEP %0d a_out=%0d psum_out=%0d",
                     step, $signed(a_out), $signed(psum_out));
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        w_load  = 1'b0;
        w_in    = '0;
        a_in    = '0;
        psum_in = '0;
        step    = 0;

        // Hold rst high across one posedge to clear regs deterministically.
        @(posedge clk); #1;
        rst = 1'b0;

        // Step 1: load w=5. Expect a_out=0, psum_out=0 (cleared on load).
        drive_and_check(1'b1, 8'sd5,  8'sd0,  32'sd0);

        // Step 2: compute a=3, psum=0. Expect a_out=3, psum_out=3*5+0=15.
        drive_and_check(1'b0, 8'sd0,  8'sd3,  32'sd0);

        // Step 3: compute a=-2, psum=10. Expect a_out=-2, psum_out=-2*5+10=0.
        drive_and_check(1'b0, 8'sd0, -8'sd2,  32'sd10);

        // Step 4: compute a=7, psum=100. Expect a_out=7, psum_out=7*5+100=135.
        drive_and_check(1'b0, 8'sd0,  8'sd7,  32'sd100);

        // Step 5: reload w=-3. Expect a_out=0, psum_out=0.
        drive_and_check(1'b1, -8'sd3, 8'sd0,  32'sd0);

        // Step 6: compute a=10, psum=200. Expect a_out=10, psum_out=10*-3+200=170.
        drive_and_check(1'b0, 8'sd0,  8'sd10, 32'sd200);

        // Step 7: compute a=-1, psum=-50. Expect a_out=-1, psum_out=-1*-3-50=-47.
        drive_and_check(1'b0, 8'sd0, -8'sd1, -32'sd50);

        // Step 8: edge — near-saturation operands. w=-3 from step 5.
        // a=127, psum=-300. Expect psum_out = 127*-3 + -300 = -381 -300 = -681.
        drive_and_check(1'b0, 8'sd0,  8'sd127, -32'sd300);

        // Step 9: a=-128 (INT8 min), psum=1000. w=-3. Expect 384 + 1000 = 1384.
        drive_and_check(1'b0, 8'sd0, -8'sd128, 32'sd1000);

        $finish;
    end

endmodule
