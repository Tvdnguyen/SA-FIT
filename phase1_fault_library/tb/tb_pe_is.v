// Gate 1 testbench for the IS PE.
//
// Same arithmetic shape as tb_pe_ws (single-PE MAC: psum_reg <= a * b + psum_in)
// but with the stationary register switched from weight to input. The sequence
// is constructed so the expected `psum_out` values are identical to the WS
// Gate 1 sequence (in_reg * w_in == w_reg * a_in), validating the dataflow-
// symmetry of the math.

`timescale 1ns/1ps

module tb_pe_is;

    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                            clk;
    reg                            rst;
    reg                            in_load;
    reg  signed [IN_BITS-1:0]      in_data;
    reg  signed [IN_BITS-1:0]      w_in;
    reg  signed [ACC_BITS-1:0]     psum_in;
    wire signed [IN_BITS-1:0]      w_out;
    wire signed [ACC_BITS-1:0]     psum_out;

    integer step;

    pe_is #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) dut (
        .clk(clk), .rst(rst),
        .in_load(in_load), .in_data(in_data),
        .w_in(w_in), .psum_in(psum_in),
        .w_out(w_out), .psum_out(psum_out)
    );

    always #5 clk = ~clk;

    task drive_and_check;
        input        next_in_load;
        input signed [IN_BITS-1:0]  next_in_data;
        input signed [IN_BITS-1:0]  next_w_in;
        input signed [ACC_BITS-1:0] next_psum_in;
        begin
            in_load = next_in_load;
            in_data = next_in_data;
            w_in    = next_w_in;
            psum_in = next_psum_in;
            @(posedge clk); #1;
            step = step + 1;
            $display("STEP %0d w_out=%0d psum_out=%0d",
                     step, $signed(w_out), $signed(psum_out));
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        in_load = 1'b0;
        in_data = '0;
        w_in    = '0;
        psum_in = '0;
        step    = 0;

        @(posedge clk); #1;
        rst = 1'b0;

        // Step 1: load in=5. Expect w_out=0, psum_out=0 (cleared on load).
        drive_and_check(1'b1, 8'sd5,  8'sd0,  32'sd0);

        // Step 2: w=3, psum=0.   Expect w_out=3,  psum_out = 5*3 + 0 = 15.
        drive_and_check(1'b0, 8'sd0,  8'sd3,  32'sd0);

        // Step 3: w=-2, psum=10. Expect w_out=-2, psum_out = 5*-2 + 10 = 0.
        drive_and_check(1'b0, 8'sd0, -8'sd2,  32'sd10);

        // Step 4: w=7, psum=100. Expect w_out=7,  psum_out = 5*7 + 100 = 135.
        drive_and_check(1'b0, 8'sd0,  8'sd7,  32'sd100);

        // Step 5: reload in=-3. Expect w_out=0, psum_out=0.
        drive_and_check(1'b1, -8'sd3, 8'sd0,  32'sd0);

        // Step 6: w=10, psum=200.  Expect w_out=10,  psum_out = -3*10 + 200 = 170.
        drive_and_check(1'b0, 8'sd0,  8'sd10, 32'sd200);

        // Step 7: w=-1, psum=-50.  Expect w_out=-1,  psum_out = -3*-1 - 50 = -47.
        drive_and_check(1'b0, 8'sd0, -8'sd1, -32'sd50);

        // Step 8: w=127 (INT8 max), psum=-300. Expect -3*127-300 = -681.
        drive_and_check(1'b0, 8'sd0,  8'sd127, -32'sd300);

        // Step 9: w=-128 (INT8 min), psum=1000. Expect -3*-128+1000 = 1384.
        drive_and_check(1'b0, 8'sd0, -8'sd128, 32'sd1000);

        $finish;
    end

endmodule
