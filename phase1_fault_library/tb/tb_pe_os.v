// Gate 1 testbench for the OS PE.
//
// OS PE math differs from WS/IS: psum_reg accumulates a*b LOCALLY, with no
// external psum_in port. So this sequence shows the running accumulator
// growing across consecutive (a, b) inputs and being zeroed by `clear`.

`timescale 1ns/1ps

module tb_pe_os;

    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                            clk;
    reg                            rst;
    reg                            clear;
    reg  signed [IN_BITS-1:0]      a_in;
    reg  signed [IN_BITS-1:0]      b_in;
    wire signed [IN_BITS-1:0]      a_out;
    wire signed [IN_BITS-1:0]      b_out;
    wire signed [ACC_BITS-1:0]     psum_out;

    integer step;

    pe_os #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) dut (
        .clk(clk), .rst(rst), .clear(clear),
        .a_in(a_in), .b_in(b_in),
        .a_out(a_out), .b_out(b_out), .psum_out(psum_out)
    );

    always #5 clk = ~clk;

    task drive_and_check;
        input        next_clear;
        input signed [IN_BITS-1:0] next_a;
        input signed [IN_BITS-1:0] next_b;
        begin
            clear = next_clear;
            a_in  = next_a;
            b_in  = next_b;
            @(posedge clk); #1;
            step = step + 1;
            $display("STEP %0d a_out=%0d b_out=%0d psum_out=%0d",
                     step, $signed(a_out), $signed(b_out), $signed(psum_out));
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        clear   = 1'b0;
        a_in    = '0;
        b_in    = '0;
        step    = 0;

        @(posedge clk); #1;
        rst = 1'b0;

        // Step 1: synchronous clear (start with clean accumulator).
        // Expect a_out=0, b_out=0, psum_out=0.
        drive_and_check(1'b1, 8'sd0, 8'sd0);

        // Step 2: a=3, b=2. Expect 3*2 + 0 = 6.
        drive_and_check(1'b0, 8'sd3,  8'sd2);

        // Step 3: a=5, b=4. Expect 5*4 + 6 = 26.
        drive_and_check(1'b0, 8'sd5,  8'sd4);

        // Step 4: a=-2, b=3. Expect -2*3 + 26 = 20.
        drive_and_check(1'b0, -8'sd2, 8'sd3);

        // Step 5: a=7, b=-10. Expect 7*-10 + 20 = -50.
        drive_and_check(1'b0, 8'sd7, -8'sd10);

        // Step 6: clear -> psum back to 0.
        drive_and_check(1'b1, 8'sd0, 8'sd0);

        // Step 7: a=10, b=10. Expect 100 + 0 = 100.
        drive_and_check(1'b0, 8'sd10, 8'sd10);

        // Step 8: a=127 (INT8 max), b=127. Expect 127*127 + 100 = 16129 + 100 = 16229.
        drive_and_check(1'b0, 8'sd127, 8'sd127);

        // Step 9: a=-128 (INT8 min), b=127. Expect -128*127 + 16229 = -16256 + 16229 = -27.
        drive_and_check(1'b0, -8'sd128, 8'sd127);

        $finish;
    end

endmodule
