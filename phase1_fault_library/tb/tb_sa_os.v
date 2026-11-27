// Gate 2+ testbench for the OS systolic array.
//
// I/O contract:
//   - Reads `inputs.mem`  (PE_ROWS*K_TILE  lines of hex, INT8, row-major:
//                          A[r,k] = line r*K_TILE + k)        -- streamed left->right.
//   - Reads `weights.mem` (K_TILE*PE_COLS  lines of hex, INT8, row-major:
//                          B[k,c] = line k*PE_COLS + c)        -- streamed top->down.
//   - Writes `output.txt` (PE_ROWS*PE_COLS lines of signed decimal INT32,
//                          row-major: O[r,c] = line r*PE_COLS + c).
//
// Cycle plan (after rst is released):
//   posedge 0: clear=1     -- synchronously zero psum_reg in every PE.
//   posedge 1..K_TILE+PE_ROWS+PE_COLS-2: clear=0, drive
//     a_bus[r] = A[r, k = cycle - r] if 0 <= cycle - r < K_TILE else 0
//     b_bus[c] = B[k = cycle - c, c] if 0 <= cycle - c < K_TILE else 0
//   After the last compute posedge, psum_bus exposes all PE_ROWS*PE_COLS
//   accumulated C[r][c] values.

`timescale 1ns/1ps

module tb_sa_os;

    parameter integer PE_ROWS  = 4;
    parameter integer PE_COLS  = 4;
    parameter integer K_TILE   = 4;
    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                                          clk;
    reg                                          rst;
    reg                                          clear;
    reg  signed [PE_ROWS*IN_BITS-1:0]            a_bus;
    reg  signed [PE_COLS*IN_BITS-1:0]            b_bus;
    wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]   psum_bus;

    sa_os #(
        .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS),
        .IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)
    ) dut (
        .clk(clk), .rst(rst), .clear(clear),
        .a_bus(a_bus), .b_bus(b_bus),
        .psum_bus(psum_bus)
    );

    always #5 clk = ~clk;

    // VCD probe (Algorithm 1 — Active Cycle Profiling).
    // Activated only when vvp is launched with +VCD=<path>; otherwise no
    // dump, so Gate 1-6 simulations keep their original cost.
    // Width 1024 bytes — must accommodate long pytest tmp paths.
    reg [8191:0] vcd_filename;
    initial begin
        if ($value$plusargs("VCD=%s", vcd_filename)) begin
            $dumpfile(vcd_filename);
            $dumpvars(0, tb_sa_os);
        end
    end

    reg signed [IN_BITS-1:0]  A_flat [0:PE_ROWS*K_TILE-1];
    reg signed [IN_BITS-1:0]  B_flat [0:K_TILE*PE_COLS-1];

    integer cycle;
    integer ri, ci;
    integer k_a, k_b;
    integer fout;
    integer last_cycle;

    initial begin
        clk   = 1'b0;
        rst   = 1'b1;
        clear = 1'b0;
        a_bus = '0;
        b_bus = '0;

        $readmemh("inputs.mem",  A_flat);
        $readmemh("weights.mem", B_flat);

        // Release reset, then clear psums on the next posedge.
        @(posedge clk); #1;
        rst   = 1'b0;
        clear = 1'b1;
        @(posedge clk); #1;
        clear = 1'b0;

        // Compute phase. The last valid (k, r, c) is (K_TILE-1, PE_ROWS-1, PE_COLS-1)
        // at cycle K_TILE + PE_ROWS + PE_COLS - 3.
        last_cycle = K_TILE + PE_ROWS + PE_COLS - 2;
        for (cycle = 0; cycle < last_cycle; cycle = cycle + 1) begin
            a_bus = '0;
            b_bus = '0;
            for (ri = 0; ri < PE_ROWS; ri = ri + 1) begin
                k_a = cycle - ri;
                if (k_a >= 0 && k_a < K_TILE) begin
                    a_bus[(ri+1)*IN_BITS-1 -: IN_BITS] = A_flat[ri*K_TILE + k_a];
                end
            end
            for (ci = 0; ci < PE_COLS; ci = ci + 1) begin
                k_b = cycle - ci;
                if (k_b >= 0 && k_b < K_TILE) begin
                    b_bus[(ci+1)*IN_BITS-1 -: IN_BITS] = B_flat[k_b*PE_COLS + ci];
                end
            end

            @(posedge clk); #1;
        end

        // Parallel readout of every PE's psum_reg.
        fout = $fopen("output.txt", "w");
        if (fout == 0) begin
            $display("ERROR: cannot open output.txt for write");
            $finish;
        end
        for (ri = 0; ri < PE_ROWS; ri = ri + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                $fwrite(fout, "%0d\n",
                    $signed(psum_bus[(ri*PE_COLS + ci + 1)*ACC_BITS-1 -: ACC_BITS]));
        $fclose(fout);

        $display("SIM_DONE PE_ROWS=%0d PE_COLS=%0d K_TILE=%0d cycles=%0d",
                 PE_ROWS, PE_COLS, K_TILE, last_cycle);
        $finish;
    end

endmodule
