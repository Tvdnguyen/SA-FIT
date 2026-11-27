// Gate 2+ testbench for the IS systolic array.
//
// I/O contract (mirrors tb_sa_ws but role-swapped):
//   - Reads `inputs.mem`  (PE_ROWS*PE_COLS lines of hex, INT8, row-major:
//                          A[r,c] = line r*PE_COLS + c) -- preloaded into PEs.
//   - Reads `weights.mem` (PE_COLS*N_TILE lines of hex, INT8, row-major:
//                          B[c,j] = line c*N_TILE + j) -- streamed top->down.
//   - Writes `output.txt` (PE_ROWS*N_TILE lines of signed decimal INT32,
//                          row-major: O[r,j] = line r*N_TILE + j).
//
// Cycle plan (after rst is released):
//   posedge 0: in_load=1, in_bus packed -> all PEs latch their A element.
//   posedge 1..N_TILE+PE_ROWS+PE_COLS-2: in_load=0, w_bus driven with
//     column-skew: w_bus[c] = B[c, j = cycle - c]  if 0 <= cycle - c < N_TILE,
//                          else 0.
//   After each posedge, capture O[r, j] from psum_bus[r] when
//     j = cycle - r - PE_COLS + 1  is in [0, N_TILE).

`timescale 1ns/1ps

module tb_sa_is;

    parameter integer PE_ROWS  = 4;
    parameter integer PE_COLS  = 4;
    parameter integer N_TILE   = 4;
    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                                          clk;
    reg                                          rst;
    reg                                          in_load;
    reg  signed [PE_ROWS*PE_COLS*IN_BITS-1:0]    in_bus;
    reg  signed [PE_COLS*IN_BITS-1:0]            w_bus;
    wire signed [PE_ROWS*ACC_BITS-1:0]           psum_bus;

    sa_is #(
        .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS),
        .IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)
    ) dut (
        .clk(clk), .rst(rst),
        .in_load(in_load),
        .in_bus(in_bus),
        .w_bus(w_bus),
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
            $dumpvars(0, tb_sa_is);
        end
    end

    reg signed [IN_BITS-1:0]  A_flat [0:PE_ROWS*PE_COLS-1];
    reg signed [IN_BITS-1:0]  B_flat [0:PE_COLS*N_TILE-1];
    reg signed [ACC_BITS-1:0] O_out  [0:PE_ROWS*N_TILE-1];

    integer cycle;
    integer rj, ci, ji;
    integer j_capture;
    integer fout;
    integer last_cycle;

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        in_load = 1'b0;
        in_bus  = '0;
        w_bus   = '0;

        for (rj = 0; rj < PE_ROWS; rj = rj + 1)
            for (ji = 0; ji < N_TILE; ji = ji + 1)
                O_out[rj*N_TILE + ji] = 0;

        $readmemh("inputs.mem",  A_flat);
        $readmemh("weights.mem", B_flat);

        // Pack A into in_bus (row-major; PE[r][c] at slice (r*PE_COLS+c)).
        for (rj = 0; rj < PE_ROWS; rj = rj + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                in_bus[(rj*PE_COLS+ci+1)*IN_BITS-1 -: IN_BITS] = A_flat[rj*PE_COLS+ci];

        // Release reset.
        @(posedge clk); #1;
        rst = 1'b0;

        // Load phase: one posedge with in_load=1.
        in_load = 1'b1;
        w_bus   = '0;
        @(posedge clk); #1;
        in_load = 1'b0;

        // Compute phase. Last-cycle T_max for j=N_TILE-1, r=PE_ROWS-1:
        //   T = j + r + PE_COLS - 1 = N_TILE + PE_ROWS + PE_COLS - 3
        last_cycle = N_TILE + PE_ROWS + PE_COLS - 2;
        for (cycle = 0; cycle < last_cycle; cycle = cycle + 1) begin
            w_bus = '0;
            for (ci = 0; ci < PE_COLS; ci = ci + 1) begin
                if ((cycle - ci) >= 0 && (cycle - ci) < N_TILE) begin
                    w_bus[(ci+1)*IN_BITS-1 -: IN_BITS] = B_flat[ci*N_TILE + (cycle - ci)];
                end
            end

            @(posedge clk); #1;

            for (rj = 0; rj < PE_ROWS; rj = rj + 1) begin
                j_capture = cycle - rj - PE_COLS + 1;
                if (j_capture >= 0 && j_capture < N_TILE) begin
                    O_out[rj*N_TILE + j_capture] =
                        $signed(psum_bus[(rj+1)*ACC_BITS-1 -: ACC_BITS]);
                end
            end
        end

        fout = $fopen("output.txt", "w");
        if (fout == 0) begin
            $display("ERROR: cannot open output.txt for write");
            $finish;
        end
        for (rj = 0; rj < PE_ROWS; rj = rj + 1)
            for (ji = 0; ji < N_TILE; ji = ji + 1)
                $fwrite(fout, "%0d\n", $signed(O_out[rj*N_TILE + ji]));
        $fclose(fout);

        $display("SIM_DONE PE_ROWS=%0d PE_COLS=%0d N_TILE=%0d cycles=%0d",
                 PE_ROWS, PE_COLS, N_TILE, last_cycle);
        $finish;
    end

endmodule
