// fv_core with register-TMR PEs: the core of the Monte Carlo campaign on
// hardened arrays.
//
// A copy of fpga_validation/rtl/fv_core.v that differs in three places. The
// arrays are fv_sa_<df>_tmr (fv_array_tmr.v), where PE (r, c) is
// pe_<df>_mfault_tmr when bit r*PE_COLS + c of HSET is set. Word 11 is
// INJ_COPY (bits 1:0, reset 0, readable): the copy of the struck register
// that an upset in a hardened PE flips; plain PEs ignore it. HSET is passed
// down to the arrays. Everything else, the word map, the sequencer and its
// cycle numbering, the capture and the INFO word, is fv_core's, so with
// HSET = 0 this core runs the plain array of fv_core. The rest of this header
// is fv_core's.
//
// Tile sequencer of the FPGA replay: one pass of the systolic array per start.
//
// The sequencer reproduces, clock for clock, the pass that the testbenches
// tb_sa_<df>_faulty.v drive in simulation, because the library and the exact
// evaluation number the cycles of that pass: cycle_idx = 1 at the load (WS,
// IS) or clear (OS) edge, k+2 at the k-th compute edge, and an upset at
// cycle_idx t acts at that edge. The host writes the stationary operands and,
// for every compute cycle, the streamed bus vector exactly as the testbench
// would drive it (skew and zero padding included), so the hardware only
// replays vectors; the skew logic lives in one place, fv_pack.py, which the
// gate tests against the simulation.
//
// Each run: one reset edge, one load edge, L = LEN + PE_ROWS + PE_COLS - 2
// compute edges, one drain cycle. After compute edge k the testbench reads the
// output bus; here the value is written to the output memory at the next edge
// (WS, IS), or, for OS, the stationary accumulators are captured after the last
// compute edge.
//
// Word address map (byte address = word address * 4):
//   region 0  registers   0 CTRL (w: bit0 start; r: bit0 busy, bit1 done,
//                           bit2 length error), 1 LEN, 2 INJ_EN, 3 INJ_CYCLE,
//                           4 INJ_PE (r[7:0], c[15:8]), 5 INJ_REG, 6 INJ_BIT,
//                           7 INFO (r), 8 DEPTH (r), 9 NCOMP (r), 10 RUNS (r),
//                           11 INJ_COPY
//   region 1  stream      lane l, compute cycle k   (write)
//   region 2  stationary  word i, 4 operands, lowest byte first (write)
//   region 3  output      lane l, compute cycle k   (read; WS, IS)
//   region 4  final acc   PE r*PE_COLS+c            (read; OS)
// with address = {region[2:0], lane[3:0], index[11:0]}.

`timescale 1ns/1ps
`default_nettype none

module fv_core_tmr #(
    parameter integer DF      = 0,      // 0 WS, 1 IS, 2 OS
    parameter integer PE_ROWS = 8,
    parameter integer PE_COLS = 8,
    parameter integer DEPTH   = 512,    // compute cycles one run can hold
    parameter integer ACC_BITS = 32,    // accumulator width, at most 32
    parameter [PE_ROWS*PE_COLS-1:0] HSET = {(PE_ROWS*PE_COLS){1'b0}}   // hardened PEs, bit r*PE_COLS+c
) (
    input  wire        clk,
    input  wire        resetn,
    input  wire        bus_we,
    input  wire [18:0] bus_waddr,
    input  wire [31:0] bus_wdata,
    input  wire [18:0] bus_raddr,
    output wire [31:0] bus_rdata      // valid one clock after bus_raddr
);
    localparam integer IN_BITS  = 8;
    localparam integer AW       = $clog2(DEPTH);
    localparam integer SW       = (DF == 0) ? PE_ROWS * IN_BITS
                                : (DF == 1) ? PE_COLS * IN_BITS
                                :             (PE_ROWS + PE_COLS) * IN_BITS;
    localparam integer SLANES   = (SW + 31) / 32;
    localparam integer NPE      = PE_ROWS * PE_COLS;
    localparam integer STATW    = (NPE + 3) / 4;
    localparam integer OLANES   = (DF == 0) ? PE_COLS : (DF == 1) ? PE_ROWS : 1;
    // INFO carries the accumulator width when it is not 32, so that a 32-bit
    // bitstream keeps the identification word it always had.
    localparam [5:0]   ACC_TAG  = (ACC_BITS == 32) ? 6'd0 : ACC_BITS[5:0];

    localparam [2:0] S_IDLE = 3'd0, S_RST = 3'd1, S_LOAD = 3'd2, S_COMP = 3'd3, S_DRAIN = 3'd4;

    wire [2:0]  w_region = bus_waddr[18:16];
    wire [3:0]  w_lane   = bus_waddr[15:12];
    wire [11:0] w_index  = bus_waddr[11:0];

    // ---------------------------------------------------------- registers
    reg  [31:0] len_r;
    reg         inj_en_r;
    reg  [31:0] inj_cycle_r;
    reg  [7:0]  inj_pe_r, inj_pe_c;
    reg  [1:0]  inj_reg_r;
    reg  [4:0]  inj_bit_r;
    reg  [1:0]  inj_copy_r;
    reg         start_p;
    reg  [STATW*32-1:0] stat;

    reg  [2:0]  st;
    reg  [AW:0] k;
    reg  [31:0] cyc;
    reg  [31:0] ncomp;
    reg         arr_rst, arr_load;
    reg         busy, done, len_err;
    reg  [31:0] runs;

    wire [31:0] want = len_r + PE_ROWS + PE_COLS - 2;

    always @(posedge clk) begin
        start_p <= 1'b0;
        if (!resetn) begin
            len_r <= 32'd0; inj_en_r <= 1'b0; inj_cycle_r <= 32'd0;
            inj_pe_r <= 8'd0; inj_pe_c <= 8'd0; inj_reg_r <= 2'd0; inj_bit_r <= 5'd0;
            inj_copy_r <= 2'd0;
        end else if (bus_we && w_region == 3'd0) begin
            case (w_index)
                12'd0: start_p     <= bus_wdata[0];
                12'd1: len_r       <= bus_wdata;
                12'd2: inj_en_r    <= bus_wdata[0];
                12'd3: inj_cycle_r <= bus_wdata;
                12'd4: begin inj_pe_r <= bus_wdata[7:0]; inj_pe_c <= bus_wdata[15:8]; end
                12'd5: inj_reg_r   <= bus_wdata[1:0];
                12'd6: inj_bit_r   <= bus_wdata[4:0];
                12'd11: inj_copy_r <= bus_wdata[1:0];
                default: ;
            endcase
        end
    end

    integer si;
    always @(posedge clk) begin
        if (bus_we && w_region == 3'd2) begin
            for (si = 0; si < STATW; si = si + 1)
                if (w_index == si) stat[si*32 +: 32] <= bus_wdata;
        end
    end

    // ---------------------------------------------------------- sequencer
    always @(posedge clk) begin
        if (!resetn) begin
            st <= S_IDLE; k <= 0; cyc <= 32'd0; ncomp <= 32'd0;
            arr_rst <= 1'b1; arr_load <= 1'b0;
            busy <= 1'b0; done <= 1'b0; len_err <= 1'b0; runs <= 32'd0;
        end else begin
            case (st)
                S_IDLE: if (start_p && !busy) begin
                    if (len_r == 32'd0 || want > DEPTH) begin
                        len_err <= 1'b1;
                    end else begin
                        len_err  <= 1'b0;
                        done     <= 1'b0;
                        busy     <= 1'b1;
                        ncomp    <= want;
                        arr_rst  <= 1'b1;
                        arr_load <= 1'b0;
                        cyc      <= 32'd0;
                        st       <= S_RST;
                    end
                end
                S_RST: begin
                    arr_rst  <= 1'b0;
                    arr_load <= 1'b1;
                    cyc      <= 32'd1;
                    st       <= S_LOAD;
                end
                S_LOAD: begin
                    arr_load <= 1'b0;
                    k        <= 0;
                    cyc      <= 32'd2;
                    st       <= S_COMP;
                end
                S_COMP: begin
                    if (k == ncomp - 1) begin
                        cyc <= 32'd0;
                        st  <= S_DRAIN;
                    end else begin
                        k   <= k + 1'b1;
                        cyc <= cyc + 32'd1;
                    end
                end
                S_DRAIN: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    runs <= runs + 32'd1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    // The upset acts only at the load and compute edges of a run.
    wire hit = inj_en_r && (cyc == inj_cycle_r) && (st == S_LOAD || st == S_COMP);

    // ---------------------------------------------------------- stream memory
    // Read address leads by one edge: the vector of compute cycle k is on the
    // memory output during the k-th compute interval.
    wire [AW-1:0] s_raddr = (st == S_COMP) ? k[AW-1:0] + 1'b1 : {AW{1'b0}};
    wire [SLANES*32-1:0] sq;

    genvar l;
    generate
        for (l = 0; l < SLANES; l = l + 1) begin : g_smem
            reg [31:0] mem [0:DEPTH-1];
            reg [31:0] q;
            always @(posedge clk)
                if (bus_we && w_region == 3'd1 && w_lane == l)
                    mem[w_index[AW-1:0]] <= bus_wdata;
            always @(posedge clk)
                q <= mem[s_raddr];
            assign sq[l*32 +: 32] = q;
        end
    endgenerate

    wire [SW-1:0] svec = (st == S_COMP) ? sq[SW-1:0] : {SW{1'b0}};

    // ---------------------------------------------------------- array
    wire [((DF == 2) ? NPE : OLANES)*ACC_BITS-1:0] psum_bus;

    generate
        if (DF == 0) begin : g_ws
            fv_sa_ws_tmr #(.PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .ACC_BITS(ACC_BITS), .HSET(HSET)) u_sa (
                .clk(clk), .rst(arr_rst), .w_load(arr_load),
                .w_bus(stat[NPE*IN_BITS-1:0]), .a_bus(svec), .psum_bus(psum_bus),
                .hit(hit), .inj_r(inj_pe_r), .inj_c(inj_pe_c),
                .inj_reg(inj_reg_r), .inj_bit(inj_bit_r), .inj_copy(inj_copy_r));
        end else if (DF == 1) begin : g_is
            fv_sa_is_tmr #(.PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .ACC_BITS(ACC_BITS), .HSET(HSET)) u_sa (
                .clk(clk), .rst(arr_rst), .in_load(arr_load),
                .in_bus(stat[NPE*IN_BITS-1:0]), .w_bus(svec), .psum_bus(psum_bus),
                .hit(hit), .inj_r(inj_pe_r), .inj_c(inj_pe_c),
                .inj_reg(inj_reg_r), .inj_bit(inj_bit_r), .inj_copy(inj_copy_r));
        end else begin : g_os
            fv_sa_os_tmr #(.PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .ACC_BITS(ACC_BITS), .HSET(HSET)) u_sa (
                .clk(clk), .rst(arr_rst), .clear(arr_load),
                .a_bus(svec[PE_ROWS*IN_BITS-1:0]),
                .b_bus(svec[SW-1:PE_ROWS*IN_BITS]), .psum_bus(psum_bus),
                .hit(hit), .inj_r(inj_pe_r), .inj_c(inj_pe_c),
                .inj_reg(inj_reg_r), .inj_bit(inj_bit_r), .inj_copy(inj_copy_r));
        end
    endgenerate

    // The output words are read as 32-bit two's complement, whatever the width.
    localparam integer NOUT = (DF == 2) ? NPE : OLANES;
    wire [NOUT*32-1:0] psum32;
    genvar e;
    generate
        for (e = 0; e < NOUT; e = e + 1) begin : g_ext
            if (ACC_BITS == 32) begin : g_same
                assign psum32[e*32 +: 32] = psum_bus[e*ACC_BITS +: ACC_BITS];
            end else begin : g_sext
                assign psum32[e*32 +: 32] = {{(32-ACC_BITS){psum_bus[e*ACC_BITS+ACC_BITS-1]}}, psum_bus[e*ACC_BITS +: ACC_BITS]};
            end
        end
    endgenerate

    // ---------------------------------------------------------- capture
    wire [2:0]  r_region = bus_raddr[18:16];
    wire [3:0]  r_lane   = bus_raddr[15:12];
    wire [11:0] r_index  = bus_raddr[11:0];

    wire          cap_we   = (st == S_COMP && k != 0) || (st == S_DRAIN);
    wire [AW-1:0] cap_addr = (st == S_DRAIN) ? ncomp[AW-1:0] - 1'b1 : k[AW-1:0] - 1'b1;

    wire [OLANES*32-1:0] oq;
    reg  [NPE*32-1:0]    fin;

    generate
        if (DF != 2) begin : g_omem
            for (l = 0; l < OLANES; l = l + 1) begin : g_lane
                reg [31:0] mem [0:DEPTH-1];
                reg [31:0] q;
                always @(posedge clk)
                    if (cap_we) mem[cap_addr] <= psum32[l*32 +: 32];
                always @(posedge clk)
                    q <= mem[r_index[AW-1:0]];
                assign oq[l*32 +: 32] = q;
            end
        end else begin : g_fin
            always @(posedge clk)
                if (st == S_DRAIN) fin <= psum32;
            assign oq = 32'd0;
        end
    endgenerate

    // ---------------------------------------------------------- read mux
    reg  [31:0] misc_q;
    reg  [2:0]  rq_region;
    reg  [3:0]  rq_lane;

    always @(posedge clk) begin
        rq_region <= r_region;
        rq_lane   <= r_lane;
        misc_q    <= 32'd0;
        if (r_region == 3'd0) begin
            case (r_index)
                12'd0:  misc_q <= {29'd0, len_err, done, busy};
                12'd1:  misc_q <= len_r;
                12'd2:  misc_q <= {31'd0, inj_en_r};
                12'd3:  misc_q <= inj_cycle_r;
                12'd4:  misc_q <= {16'd0, inj_pe_c, inj_pe_r};
                12'd5:  misc_q <= {30'd0, inj_reg_r};
                12'd6:  misc_q <= {27'd0, inj_bit_r};
                12'd7:  misc_q <= {8'hF5, ACC_TAG, DF[1:0], PE_COLS[7:0], PE_ROWS[7:0]};
                12'd8:  misc_q <= DEPTH;
                12'd9:  misc_q <= ncomp;
                12'd10: misc_q <= runs;
                12'd11: misc_q <= {30'd0, inj_copy_r};
                default: misc_q <= 32'd0;
            endcase
        end else if (r_region == 3'd4 && DF == 2) begin
            misc_q <= fin[r_index[$clog2(NPE)-1:0]*32 +: 32];
        end
    end

    assign bus_rdata = (rq_region == 3'd3) ? oq[rq_lane*32 +: 32] : misc_q;

endmodule

`default_nettype wire
