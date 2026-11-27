// Every flip-flop that TMR and DMR add to an input-stationary PE, struck one at a time.
//
// Compile with -D ROWS=<r> -D COLS=<c> -D PR=<row> -D PC=<col>; PE(PR, PC) is
// protected. Four arrays see the same random stimulus: the plain array, a second
// plain array that takes the same upsets on its only copy, TMR and DMR. Every
// 24 cycles one bit of one copy of the PE's input, weight or accumulator register
// flips, in turn over every bit and every copy, 288 upsets in all. An upset in a
// TMR copy must leave the output equal to the plain array's on every cycle; an
// upset in either DMR copy must raise err within two posedges, after which the
// controller re-executes the tile; err must never rise without an upset. The
// upsets on the second plain array must change its output at least once, which
// shows the flips land.

`timescale 1ns/1ps
`default_nettype none

module tb_replica_upset;

    localparam integer R  = `ROWS;
    localparam integer C  = `COLS;
    localparam integer IB = 8;
    localparam integer AB = 32;
    localparam integer PR = `PR, PC = `PC;
    localparam [R*C-1:0] PSET = {{(R*C-1){1'b0}}, 1'b1} << (PR*C + PC);
    localparam integer W1 = R*C*IB, W2 = C*IB, WO = R*AB;
    localparam integer GAP = 24, N_UPSETS = (IB + IB + AB) * 6;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg ld  = 1'b0;
    integer seed = 20261014;
    reg  [W1-1:0] bus1 = {W1{1'b0}};
    reg  [W2-1:0] bus2 = {W2{1'b0}};
    wire [WO-1:0] o_ref, o_ref2, o_tmr, o_dmr;
    wire e_ref, e_ref2, e_tmr, e_dmr;

    sa_is_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(0), .PSET(PSET)) u_ref (.clk(clk), .rst(rst),
        .in_load(ld), .in_bus(bus1), .w_bus(bus2), .psum_bus(o_ref), .rc_load(1'b0),
        .rc_min(32'sd0), .rc_max(32'sd0), .err(e_ref));
    sa_is_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(0), .PSET(PSET)) u_ref2 (.clk(clk), .rst(rst),
        .in_load(ld), .in_bus(bus1), .w_bus(bus2), .psum_bus(o_ref2), .rc_load(1'b0),
        .rc_min(32'sd0), .rc_max(32'sd0), .err(e_ref2));
    sa_is_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(1), .PSET(PSET)) u_tmr (.clk(clk), .rst(rst),
        .in_load(ld), .in_bus(bus1), .w_bus(bus2), .psum_bus(o_tmr), .rc_load(1'b0),
        .rc_min(32'sd0), .rc_max(32'sd0), .err(e_tmr));
    sa_is_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(2), .PSET(PSET)) u_dmr (.clk(clk), .rst(rst),
        .in_load(ld), .in_bus(bus1), .w_bus(bus2), .psum_bus(o_dmr), .rc_load(1'b0),
        .rc_min(32'sd0), .rc_max(32'sd0), .err(e_dmr));

    always #5 clk = ~clk;

    // Upset u walks the registers input, weight, accumulator, each bit of each, and
    // each copy of each bit: 0-2 the TMR copies, 3-4 the DMR copies, 5 the plain one.
    integer cyc = 0, k, u = 0, sel_reg = 0, sel_bit = 0, sel_copy = 0;
    event strike;
    integer tmr_bad = 0, dmr_missed = 0, dmr_false = 0, flips_seen = 0, upsets = 0;
    integer dmr_wait = 0;

    task pick(input integer v);
        integer rest;
        begin
            if (v < IB * 6) begin sel_reg = 0; rest = v; end
            else if (v < 2 * IB * 6) begin sel_reg = 1; rest = v - IB * 6; end
            else begin sel_reg = 2; rest = v - 2 * IB * 6; end
            sel_bit = rest / 6;
            sel_copy = rest % 6;
        end
    endtask

    genvar gb;
    generate
        for (gb = 0; gb < IB; gb = gb + 1) begin : g_in
            always @(strike) if (sel_reg == 0 && sel_bit == gb) case (sel_copy)
                0: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_tmr.r0 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_tmr.r0;
                1: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_tmr.r1 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_tmr.r1;
                2: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_tmr.r2 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_tmr.r2;
                3: u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_in.g_bit[gb].g_dmr.r0 = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_in.g_bit[gb].g_dmr.r0;
                4: u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_in.g_bit[gb].g_dmr.r1 = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_in.g_bit[gb].g_dmr.r1;
                default: u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_one.r = ~u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_in.g_bit[gb].g_one.r;
            endcase
        end
        for (gb = 0; gb < IB; gb = gb + 1) begin : g_w
            always @(strike) if (sel_reg == 1 && sel_bit == gb) case (sel_copy)
                0: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_tmr.r0 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_tmr.r0;
                1: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_tmr.r1 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_tmr.r1;
                2: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_tmr.r2 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_tmr.r2;
                3: u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_w.g_bit[gb].g_dmr.r0 = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_w.g_bit[gb].g_dmr.r0;
                4: u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_w.g_bit[gb].g_dmr.r1 = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_w.g_bit[gb].g_dmr.r1;
                default: u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_one.r = ~u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_w.g_bit[gb].g_one.r;
            endcase
        end
        for (gb = 0; gb < AB; gb = gb + 1) begin : g_p
            always @(strike) if (sel_reg == 2 && sel_bit == gb) case (sel_copy)
                0: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_tmr.r0 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_tmr.r0;
                1: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_tmr.r1 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_tmr.r1;
                2: u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_tmr.r2 = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_tmr.r2;
                3: u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[gb].g_dmr.r0 = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[gb].g_dmr.r0;
                4: u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[gb].g_dmr.r1 = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[gb].g_dmr.r1;
                default: u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_one.r = ~u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[gb].g_one.r;
            endcase
        end
    endgenerate

    initial begin
        #200;
        forever begin
            @(negedge clk);
            rst = (cyc < 2);
            ld  = (cyc % 16 == 2);
            if (ld) for (k = 0; k < W1 / IB; k = k + 1) bus1[k*IB +: IB] = $random(seed);
            for (k = 0; k < W2 / IB; k = k + 1) bus2[k*IB +: IB] = $random(seed);
            if (cyc >= 30 && (cyc - 30) % GAP == 0 && u < N_UPSETS) begin
                if (dmr_wait > 0) dmr_missed = dmr_missed + 1;
                pick(u);
                -> strike;
                upsets = upsets + 1;
                dmr_wait = (sel_copy == 3 || sel_copy == 4) ? 3 : 0;
                u = u + 1;
            end
            cyc = cyc + 1;
        end
    end

    // The upset lands at a negedge; err is the register of the per-bit mismatch,
    // so it rises at the next posedge.
    always @(posedge clk) if (cyc > 3) begin
        #1;
        if (o_tmr !== o_ref) begin
            tmr_bad = tmr_bad + 1;
            if (tmr_bad < 4) $display("TMR differs at %0d (upset %0d)", cyc, u - 1);
        end
        if (o_ref2 !== o_ref) flips_seen = flips_seen + 1;
        if (e_dmr) begin
            if (dmr_wait > 0) dmr_wait = 0;
            else begin
                dmr_false = dmr_false + 1;
                if (dmr_false < 4) $display("DMR err without upset at %0d", cyc);
            end
        end else if (dmr_wait > 0) begin
            dmr_wait = dmr_wait - 1;
            if (dmr_wait == 1) begin
                dmr_missed = dmr_missed + 1;
                dmr_wait = 0;
                if (dmr_missed < 4) $display("DMR missed upset %0d", u - 1);
            end
        end
        if (u == N_UPSETS && (cyc - 30) % GAP == GAP - 1) begin
            if (tmr_bad == 0 && dmr_missed == 0 && dmr_false == 0 && flips_seen > 0)
                $display("REPLICA_PASS: %0d upsets on PE(%0d,%0d), plain array changed on %0d cycles",
                         upsets, PR, PC, flips_seen);
            else
                $display("REPLICA_FAIL: upsets=%0d tmr_bad=%0d dmr_missed=%0d dmr_false=%0d flips_seen=%0d",
                         upsets, tmr_bad, dmr_missed, dmr_false, flips_seen);
            $finish;
        end
    end

endmodule

`default_nettype wire
