// Gate 2 testbench for the WS systolic array.
//
// I/O contract:
//   - Reads `weights.mem` (PE_ROWS*PE_COLS lines of hex, INT8, row-major
//     B[r,c] = line r*PE_COLS + c).
//   - Reads `inputs.mem`  (M_TILE*PE_ROWS  lines of hex, INT8, row-major
//     A[m,k] = line m*PE_ROWS + k).
//   - Writes `output.txt` (M_TILE*PE_COLS lines of signed decimal INT32,
//     row-major O[m,n] = line m*PE_COLS + n).
//
// Cycle plan (after rst is released):
//   posedge 0: w_load=1, w_bus packed -> all PEs latch their weight.
//   posedge 1..M_TILE+PE_ROWS+PE_COLS-2: w_load=0, a_bus driven with row-skew
//     a_bus[r] = A[m = cycle - r, k = r]  if 0 <= cycle - r < M_TILE, else 0.
//   After each posedge, capture O[m, c] from psum_bus[c] when
//     m = cycle - PE_ROWS + 1 - c  is in [0, M_TILE).

`timescale 1ns/1ps

module tb_sa_ws;

    parameter integer PE_ROWS  = 4;
    parameter integer PE_COLS  = 4;
    parameter integer M_TILE   = 4;
    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                                          clk;
    reg                                          rst;
    reg                                          w_load;
    reg  signed [PE_ROWS*PE_COLS*IN_BITS-1:0]    w_bus;
    reg  signed [PE_ROWS*IN_BITS-1:0]            a_bus;
    wire signed [PE_COLS*ACC_BITS-1:0]           psum_bus;

    sa_ws #(
        .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS),
        .IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)
    ) dut (
        .clk(clk), .rst(rst),
        .w_load(w_load),
        .w_bus(w_bus),
        .a_bus(a_bus),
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
            $dumpvars(0, tb_sa_ws);
        end
    end

    // Memories
    reg signed [IN_BITS-1:0]  W_flat [0:PE_ROWS*PE_COLS-1];
    reg signed [IN_BITS-1:0]  A_flat [0:M_TILE*PE_ROWS-1];
    reg signed [ACC_BITS-1:0] O_out  [0:M_TILE*PE_COLS-1];

    integer cycle;
    integer mi, ri, ci;
    integer m_capture;
    integer fout;
    integer last_cycle;

    initial begin
        clk    = 1'b0;
        rst    = 1'b1;
        w_load = 1'b0;
        w_bus  = '0;
        a_bus  = '0;

        for (mi = 0; mi < M_TILE; mi = mi + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                O_out[mi*PE_COLS + ci] = 0;

        $readmemh("weights.mem", W_flat);
        $readmemh("inputs.mem",  A_flat);

        // Pack weights into a flat bus (row-major: PE[r][c] at slice (r*PE_COLS+c)).
        for (ri = 0; ri < PE_ROWS; ri = ri + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                w_bus[(ri*PE_COLS+ci+1)*IN_BITS-1 -: IN_BITS] = W_flat[ri*PE_COLS+ci];

        // Release reset on the first posedge.
        @(posedge clk); #1;
        rst = 1'b0;

        // Load phase: one posedge with w_load=1.
        w_load = 1'b1;
        a_bus  = '0;
        @(posedge clk); #1;
        w_load = 1'b0;

        // Compute phase.
        last_cycle = M_TILE + PE_ROWS + PE_COLS - 2;
        for (cycle = 0; cycle < last_cycle; cycle = cycle + 1) begin
            a_bus = '0;
            for (ri = 0; ri < PE_ROWS; ri = ri + 1) begin
                if ((cycle - ri) >= 0 && (cycle - ri) < M_TILE) begin
                    a_bus[(ri+1)*IN_BITS-1 -: IN_BITS] = A_flat[(cycle-ri)*PE_ROWS + ri];
                end
            end

            @(posedge clk); #1;

            for (ci = 0; ci < PE_COLS; ci = ci + 1) begin
                m_capture = cycle - PE_ROWS + 1 - ci;
                if (m_capture >= 0 && m_capture < M_TILE) begin
                    O_out[m_capture*PE_COLS + ci] =
                        $signed(psum_bus[(ci+1)*ACC_BITS-1 -: ACC_BITS]);
                end
            end
        end

        // Write decimal-signed output. Python parses with int(line).
        fout = $fopen("output.txt", "w");
        if (fout == 0) begin
            $display("ERROR: cannot open output.txt for write");
            $finish;
        end
        for (mi = 0; mi < M_TILE; mi = mi + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                $fwrite(fout, "%0d\n", $signed(O_out[mi*PE_COLS + ci]));
        $fclose(fout);

        $display("SIM_DONE PE_ROWS=%0d PE_COLS=%0d M_TILE=%0d cycles=%0d",
                 PE_ROWS, PE_COLS, M_TILE, last_cycle);
        $finish;
    end

endmodule
