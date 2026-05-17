#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <string>
#include <algorithm>
#include <numeric>
#include <print>


using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;

// Скалярний добуток (a, b) 
static double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// |v|^2
static double norm2(const Vec& v) { return dot(v, v); }

// |v|
static double norm(const Vec& v) { return std::sqrt(norm2(v)); }

// a -= c · b
static void sub_scaled(Vec& a, double c, const Vec& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= c * b[i];
}

struct GSData {
    Matrix star;
    std::vector<Vec> mu;
    Vec B;
};

static GSData compute_gs(const Matrix& basis) {
    int m = (int)basis.size();
    int n = (int)basis[0].size();
    GSData g;
    g.star.assign(m, Vec(n, 0.0));
    g.mu.assign(m, Vec(m, 0.0));
    g.B.resize(m, 0.0);
    for (int i = 0; i < m; ++i) {
        g.star[i] = basis[i];
        for (int j = 0; j < i; ++j) {
            if (g.B[j] < 1e-14) continue;
            g.mu[i][j] = dot(basis[i], g.star[j]) / g.B[j];
            sub_scaled(g.star[i], g.mu[i][j], g.star[j]);
        }
        g.B[i] = norm2(g.star[i]);
    }
    return g;
}

// after swpa   
static void recompute_gs_from(const Matrix& basis, GSData& g, int from) {
    int m = (int)basis.size();
    for (int i = from; i < m; ++i) {
        g.star[i] = basis[i];
        for (int j = 0; j < i; ++j) {
            if (g.B[j] < 1e-14) continue;
            g.mu[i][j] = dot(basis[i], g.star[j]) / g.B[j];
            sub_scaled(g.star[i], g.mu[i][j], g.star[j]);
        }
        g.B[i] = norm2(g.star[i]);
    }
}

struct LLLMetrics {
    Matrix basis;
    long long swaps;
    double hadamard;
    double b1_norm;
    double time_ms;
};

static LLLMetrics lll(Matrix basis, double delta) {
    using Clock = std::chrono::high_resolution_clock;
    auto t0 = Clock::now();

    int m = (int)basis.size();
    int n = (int)basis[0].size();
    long long swap_cnt = 0;

    GSData g = compute_gs(basis);

    int k = 1;
    while (k < m) {
        for (int j = k - 1; j >= 0; --j) {
            double mu_kj = g.mu[k][j];
            if (std::abs(mu_kj) > 0.5) {
                long long r = (long long)std::round(mu_kj);
                for (int i = 0; i < n; ++i)
                    basis[k][i] -= (double)r * basis[j][i];
                g.mu[k][j] -= (double)r;
                for (int l = 0; l < j; ++l)
                    g.mu[k][l] -= (double)r * g.mu[j][l];
            }
        }

        double mu_sq = g.mu[k][k - 1] * g.mu[k][k - 1];
        double rhs = (delta - mu_sq) * g.B[k - 1];

        if (g.B[k] < rhs) {
            std::swap(basis[k - 1], basis[k]);
            ++swap_cnt;
            recompute_gs_from(basis, g, k - 1);
            if (k > 1) --k;
        }
        else {
            ++k;
        }
    }

    auto t1 = Clock::now();
    double time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    GSData fg = compute_gs(basis);
    double log_vol = 0.0;
    double log_prod = 0.0;
    for (int i = 0; i < m; ++i) {
        log_vol += 0.5 * std::log(std::max(fg.B[i], 1e-300));
        log_prod += std::log(std::max(norm(basis[i]), 1e-300));
    }
    double hadamard = std::exp((log_vol - log_prod) / (double)m);

    return { basis, swap_cnt, hadamard, norm(basis[0]), time_ms };
}

static bool is_full_rank(const Matrix& B, double eps = 1e-10) {
    const GSData g = compute_gs(B);
    for (double bi : g.B) if (bi < eps) return false;
    return true;
}

static Matrix random_matrix(int n, int range, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-range, range);
    Matrix B;
    int attempts = 0;
    do {
        B.assign(n, Vec(n));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                B[i][j] = (double)dist(rng);
        if (++attempts > 500) {
            for (int i = 0; i < n; ++i)
                B[i][i] += (double)(n * range * 2);
            break;
        }
    } while (!is_full_rank(B));
    return B;
}

static void print_table(int n, const std::vector<double>& deltas, const std::vector<double>& t_avg, const std::vector<double>& s_avg, const std::vector<double>& h_avg, const std::vector<double>& b_avg) {

    std::println("\n  +----------+-------------+-----------+----------------+------------+");
    std::println("  |    Усереднені результати LLL  (n={:2d}, 50 матриць)                 |", n);
    std::println("  +----------+-------------+-----------+----------------+------------+");
    std::println("  |    delta |   Час (мс)  |   Swaps   |    Hadamard    |   ||b1||   |");
    std::println("  +----------+-------------+-----------+----------------+------------+");
    for (size_t i = 0; i < deltas.size(); ++i) {
        std::println("  |   {:.2f}   | {:11.5f} | {:9.2f} | {:14.10f} | {:10.4f} |", deltas[i], t_avg[i], s_avg[i], h_avg[i], b_avg[i]);
    }
    std::println("  +----------+-------------+-----------+----------------+------------+");
}

static void bar(const std::string& title, const std::string& x_label, const std::vector<double>& xs, const std::vector<double>& ys, int H = 10) {

    double ymin = *std::min_element(ys.begin(), ys.end());
    double ymax = *std::max_element(ys.begin(), ys.end());
    if (ymax <= ymin + 1e-12) ymax = ymin + 1.0;

    std::vector<int> heights;
    for (double y : ys) {
        int h = (int)std::round(((y - ymin) / (ymax - ymin)) * (double)H);
        heights.push_back(std::max(1, std::min(h, H)));
    }

    std::println("\n    {}", title);
    for (int row = H; row >= 1; --row) {
        if (row == H) std::print("  {:10.4f} |", ymax);
        else if (row == H / 2) std::print("  {:10.4f} |", (ymin + ymax) / 2.0);
        else  std::print("             |");

        for (int h : heights) std::print("{}", (row <= h) ? "  ##  " : "      ");
        std::println("");
    }
    std::print("  {:10.4f} +", ymin);
    for (size_t i = 0; i < xs.size(); ++i) std::print("------");
    std::println("");
    std::print("             ");
    for (double x : xs) std::print(" {:.2f} ", x);
    std::println("  ({})", x_label);
}

static void save_csv(const std::string& fn, int n, const std::vector<double>& deltas, const std::vector<double>& t_avg, const std::vector<double>& s_avg, const std::vector<double>& h_avg, const std::vector<double>& b_avg) {

    std::ofstream f(fn);
    if (!f) return; 
    f << "n,delta,avg_time_ms,avg_swaps,avg_hadamard,avg_b1_norm\n";
    for (size_t i = 0; i < deltas.size(); ++i) {
        f << std::format("{},{:.2f},{:.8f},{:.4f},{:.12f},{:.8f}\n", n, deltas[i], t_avg[i], s_avg[i], h_avg[i], b_avg[i]);
    }
    std::println("  [CSV] ++: {}", fn);
}

static void save_matrices_txt(const std::string& fn, int n, const std::vector<Matrix>& matrices, const std::vector<double>& deltas, const std::vector<std::vector<LLLMetrics>>& res) {
    std::ofstream f(fn);
    if (!f) { std::println(stderr, "  [!] Не вдалося зберегти: {}", fn); return; }

    f << "Теоретико-числові алгоритми в криптології — Розрахункова робота\n";
    f << "Алгоритм LLL: згенеровані матриці та обчислені коефіцієнти\n";
    f << std::format("Розмірність: n={}  Кількість матриць: {}  Діапазон: [-100, 100]\n\n", n, matrices.size());

    for (size_t idx = 0; idx < matrices.size(); ++idx) {
        f << std::format("Матриця #{} (рядки = базисні вектори b_i)\n", idx + 1);
        for (const auto& row : matrices[idx]) {
            for (double v : row) {
                f << std::format("{:7.0f}", v);
            }
            f << "\n";
        }
        f << "\nРезультати LLL:\n";
        f << "   delta    time_ms         swaps    hadamard           norm_b1\n";
        for (size_t di = 0; di < deltas.size(); ++di) {
            const auto& r = res[di][idx];
            f << std::format("   {:.2f}  {:14.6f}  {:8d}  {:14.10f}  {:12.6f}\n", deltas[di], r.time_ms, r.swaps, r.hadamard, r.b1_norm);
        }
        f << "\n";
    }
    std::println("  [TXT] ++: {}", fn);
}

struct ExpStats {
    std::vector<double> t_avg;
    std::vector<double> s_avg;
    std::vector<double> h_avg;
    std::vector<double> b_avg;
};

static ExpStats run_experiment(int n, int num_mat, const std::vector<double>& deltas, int range, std::mt19937& rng, const std::string& prefix, bool save_txt = false) {

    std::vector<Matrix> mats;
    mats.reserve(num_mat);
    for (int i = 0; i < num_mat; ++i)
        mats.push_back(random_matrix(n, range, rng));


    std::vector<std::vector<LLLMetrics>> all_res(deltas.size());
    for (auto& v : all_res) v.reserve(num_mat);

    for (size_t di = 0; di < deltas.size(); ++di) {
        for (const auto& mat : mats)
            all_res[di].push_back(lll(mat, deltas[di]));
    }

    ExpStats stats;
    stats.t_avg.resize(deltas.size());
    stats.s_avg.resize(deltas.size());
    stats.h_avg.resize(deltas.size());
    stats.b_avg.resize(deltas.size());

    for (size_t di = 0; di < deltas.size(); ++di) {
        double st = 0, ss = 0, sh = 0, sb = 0;
        for (const auto& r : all_res[di]) {
            st += r.time_ms;
            ss += (double)r.swaps;
            sh += r.hadamard;
            sb += r.b1_norm;
        }
        double inv = 1.0 / (double)num_mat;
        stats.t_avg[di] = st * inv;
        stats.s_avg[di] = ss * inv;
        stats.h_avg[di] = sh * inv;
        stats.b_avg[di] = sb * inv;
    }

    print_table(n, deltas, stats.t_avg, stats.s_avg, stats.h_avg, stats.b_avg);
    bar("Коефіцієнт Адамара H(B) від delta", "delta", deltas, stats.h_avg);
    bar("Довжина ||b1|| від delta", "delta", deltas, stats.b_avg);
    bar("Кількість swap від delta", "delta", deltas, stats.s_avg);
    bar("Час роботи (мс) від delta", "delta", deltas, stats.t_avg);

    save_csv(prefix + "_results.csv", n, deltas, stats.t_avg, stats.s_avg, stats.h_avg, stats.b_avg);
    if (save_txt) {
        save_matrices_txt(prefix + "_matrices.txt", n, mats, deltas, all_res);
    }

    return stats;
}

int main() {

    std::println("      РОЗРАХУНКОВА РОБОТА: Реалізація алгоритму LLL");


    constexpr int N_MAIN = 30;
    constexpr int NUM_MATRICES = 50;
    constexpr int ELEM_RANGE = 100;

    const std::vector<double> DELTAS = { 0.50, 0.75, 0.90, 0.95, 0.99 };
    std::mt19937 rng(12354567890UL);


    std::println("\n  ОСНОВНЕ ЗАВДАННЯ  (n={}, 50 матриць, [-100,100])", N_MAIN);


    ExpStats main_stats = run_experiment( N_MAIN, NUM_MATRICES, DELTAS, ELEM_RANGE, rng, "lll_n30", true);


    std::println("\n  ДОДАТКОВЕ ЗАВДАННЯ  (n > 40)");

    const std::vector<int> EXTRA_NS = { 45, 50, 60 };

    std::vector<double> dim_axis_d = { (double)N_MAIN };
    std::vector<double> time_075 = { main_stats.t_avg[1] };
    std::vector<double> time_099 = { main_stats.t_avg[4] };

    for (int n_extra : EXTRA_NS) {
        std::string prefix = std::format("lll_n{}", n_extra);
        ExpStats es = run_experiment(
            n_extra, NUM_MATRICES, DELTAS, ELEM_RANGE, rng,
            prefix, false);


        dim_axis_d.push_back((double)n_extra);
        time_075.push_back(es.t_avg[1]);
        time_099.push_back(es.t_avg[4]);
    }

    std::println("  Залежність часу від розмірності решітки (50 матриць)");
    std::println("  +------+------------------+------------------+");
    std::println("  |  n   |  Час (d=0.75)    |  Час (d=0.99)    |");
    std::println("  +------+------------------+------------------+");

    std::vector<int> dim_axis = { N_MAIN };
    for (int ne : EXTRA_NS) dim_axis.push_back(ne);
    for (size_t i = 0; i < dim_axis.size(); ++i) {
        std::println("  | {:4d} | {:14.6f} мс | {:14.6f} мс |", dim_axis[i], time_075[i], time_099[i]);
    }
    std::println("  +------+------------------+------------------+");

    bar("Час роботи (мс) від n  [delta=0.75]", "n", dim_axis_d, time_075, 8);


    std::println("  АНАЛІЗ: Час роботи від розмірності");

    std::println("  Теоретична складність LLL: O(m^5 * n * log^3(max||bi||)) / log(1/delta)");

    if (time_075.size() > 1) {
        double ratio_t = time_075.back() / std::max(time_075.front(), 1e-12);
        double ratio_n = dim_axis_d.back() / dim_axis_d.front();
        double emp_exp = std::log(ratio_t) / std::log(ratio_n);
        std::println("  Спостережено: n зросло у {:.1f}x, час — у {:.1f}x", ratio_n, ratio_t);
        std::println("  Емпіричний показник степеня: приблизно {:.2f}", emp_exp);
    }

    {
        std::ofstream f("lll_time_vs_dim.csv");
        if (f) {
            f << "n,avg_time_ms_d075,avg_time_ms_d099\n";

            for (size_t i = 0; i < dim_axis.size(); ++i) {

                f << std::format("{},{:.8f},{:.8f}\n", dim_axis[i], time_075[i], time_099[i]);

            }

            std::println("  [CSV] +++: lll_time_vs_dim.csv");
        }
    }


    std::println(" lll_n30_results.csv   -- авг результати ");
    std::println(" lll_n30_matrices.txt  -- 50 матриць + коефіцієнти ");
    std::println(" lll_n45/50/60_results.csv -- допка завдання ");
    std::println(" lll_time_vs_dim.csv   -- час от н");


    return 0;
}