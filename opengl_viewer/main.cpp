/*
 * Lab 7 (Option 2): OpenGL 3D Trajectory Visualizer & Comb Animation
 * - Loads 3D hair comb model (.obj + .mtl) exported from Blender
 * - Loads reconstructed 3D trajectories from UCI ADL Wrist-worn Accelerometer dataset
 * - Animates the 3D comb along the trajectory with smooth interpolation & orientation
 * - Renders time-colored 3D trajectory, active trail, start/end markers, acceleration vector,
 *   real-time accelerometer oscilloscope HUD, and timeline progress bar.
 *
 * Build (MinGW g++):
 *   g++ -O2 -std=c++17 main.cpp -o ../lab7_adl_opengl.exe -lopengl32 -lglu32 -lgdi32 -luser32
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <windowsx.h>
#include <GL/gl.h>
#include <GL/glu.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static constexpr float PI = 3.14159265358979323846f;
static constexpr float RAD2DEG = 180.0f / PI;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct Material {
    float kd[3] = {0.75f, 0.45f, 0.25f};
    float ks[3] = {0.35f, 0.35f, 0.35f};
    float ns = 48.0f;
};

struct Triangle {
    Vec3 v[3];
    Vec3 n[3];
    int mat_idx = 0;
};

struct ObjModel {
    std::vector<Material> materials;
    std::vector<Triangle> triangles;
    bool loaded = false;
};

struct Sample {
    float t = 0.0f;
    Vec3 pos;
    float pitch = 0.0f, yaw = 0.0f, roll = 0.0f;
    Vec3 acc_g;
};

struct Trajectory {
    std::string class_name;
    std::string filename;
    float fs = 32.0f;
    std::vector<Sample> samples;
};

// ---------------- Global Application State ----------------
static ObjModel g_comb;
static std::vector<Trajectory> g_tracks;
static int g_track_idx = 0;

static bool g_playing = true;
static float g_time_sec = 0.0f;
static float g_speed = 1.0f;
static bool g_show_full_traj = true;
static bool g_show_acc_vec = true;

// Orbit camera state
static float g_cam_yaw = -38.0f;
static float g_cam_pitch = 22.0f;
static float g_cam_dist = 6.2f;
static Vec3 g_cam_target = {0.0f, 0.0f, 0.0f};
static bool g_dragging_left = false;
static bool g_dragging_right = false;
static int g_last_mx = 0, g_last_my = 0;

static int g_win_w = 1280;
static int g_win_h = 760;
static GLuint g_font_base = 0;
static HWND g_hwnd = nullptr;
static HDC g_hdc = nullptr;
static HGLRC g_hglrc = nullptr;

// Optional CLI screenshot mode
static std::string g_auto_screenshot_path;
static float g_auto_screenshot_t = -1.0f;

// ---------------- Helpers ----------------
static Vec3 lerp3(const Vec3& a, const Vec3& b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

static void turboColor(float t, float& r, float& g, float& b) {
    t = std::clamp(t, 0.0f, 1.0f);
    // Smooth blue -> cyan -> green -> yellow -> red gradient
    if (t < 0.25f) {
        float u = t / 0.25f;
        r = 0.12f * (1.0f - u);
        g = 0.35f + 0.55f * u;
        b = 0.95f;
    } else if (t < 0.5f) {
        float u = (t - 0.25f) / 0.25f;
        r = 0.15f * u;
        g = 0.90f;
        b = 0.95f * (1.0f - u) + 0.25f * u;
    } else if (t < 0.75f) {
        float u = (t - 0.5f) / 0.25f;
        r = 0.15f + 0.85f * u;
        g = 0.90f - 0.10f * u;
        b = 0.25f * (1.0f - u);
    } else {
        float u = (t - 0.75f) / 0.25f;
        r = 1.0f;
        g = 0.80f * (1.0f - u) + 0.15f * u;
        b = 0.10f * u;
    }
}

static std::string getDirOf(const std::string& path) {
    size_t pos = path.find_last_of("\\/");
    return (pos == std::string::npos) ? "" : path.substr(0, pos + 1);
}

// ---------------- MTL & OBJ Loader ----------------
static void loadMtl(const std::string& mtl_path,
                    std::vector<Material>& mats,
                    std::map<std::string, int>& mat_map) {
    std::ifstream in(mtl_path);
    if (!in.is_open()) return;
    std::string line;
    int cur = -1;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "newmtl") {
            std::string name;
            iss >> name;
            cur = static_cast<int>(mats.size());
            mats.push_back(Material{});
            mat_map[name] = cur;
        } else if (tag == "Kd" && cur >= 0) {
            iss >> mats[cur].kd[0] >> mats[cur].kd[1] >> mats[cur].kd[2];
        } else if (tag == "Ks" && cur >= 0) {
            iss >> mats[cur].ks[0] >> mats[cur].ks[1] >> mats[cur].ks[2];
        } else if (tag == "Ns" && cur >= 0) {
            float ns = 48.0f;
            iss >> ns;
            mats[cur].ns = std::clamp(ns * 0.15f, 8.0f, 128.0f);
        }
    }
}

static bool loadObj(const std::string& obj_path, ObjModel& model) {
    std::ifstream in(obj_path);
    if (!in.is_open()) return false;

    std::vector<Vec3> verts;
    std::vector<Vec3> norms;
    std::map<std::string, int> mat_map;
    model.materials.clear();
    model.triangles.clear();
    model.materials.push_back(Material{}); // default material 0
    int cur_mat = 0;

    std::string dir = getDirOf(obj_path);
    std::string line;

    auto parseFaceVert = [](const std::string& tok, int& vi, int& ni) {
        vi = 0;
        ni = 0;
        size_t s1 = tok.find('/');
        if (s1 == std::string::npos) {
            vi = std::stoi(tok);
            return;
        }
        vi = std::stoi(tok.substr(0, s1));
        size_t s2 = tok.find('/', s1 + 1);
        if (s2 != std::string::npos && s2 + 1 < tok.size()) {
            ni = std::stoi(tok.substr(s2 + 1));
        }
    };

    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "mtllib") {
            std::string mtl_file;
            std::getline(iss >> std::ws, mtl_file);
            loadMtl(dir + mtl_file, model.materials, mat_map);
        } else if (tag == "usemtl") {
            std::string mname;
            iss >> mname;
            auto it = mat_map.find(mname);
            cur_mat = (it != mat_map.end()) ? it->second : 0;
        } else if (tag == "v") {
            Vec3 v;
            iss >> v.x >> v.y >> v.z;
            verts.push_back(v);
        } else if (tag == "vn") {
            Vec3 n;
            iss >> n.x >> n.y >> n.z;
            norms.push_back(n);
        } else if (tag == "f") {
            std::vector<std::pair<int, int>> fverts;
            std::string tok;
            while (iss >> tok) {
                int vi = 0, ni = 0;
                parseFaceVert(tok, vi, ni);
                if (vi < 0) vi = static_cast<int>(verts.size()) + 1 + vi;
                if (ni < 0) ni = static_cast<int>(norms.size()) + 1 + ni;
                fverts.push_back({vi - 1, ni - 1});
            }
            for (size_t i = 1; i + 1 < fverts.size(); ++i) {
                Triangle tri;
                tri.mat_idx = cur_mat;
                int idx[3] = {0, static_cast<int>(i), static_cast<int>(i + 1)};
                for (int k = 0; k < 3; ++k) {
                    int vi = fverts[idx[k]].first;
                    int ni = fverts[idx[k]].second;
                    if (vi >= 0 && vi < static_cast<int>(verts.size())) tri.v[k] = verts[vi];
                    if (ni >= 0 && ni < static_cast<int>(norms.size())) {
                        tri.n[k] = norms[ni];
                    } else {
                        tri.n[k] = {0.0f, 1.0f, 0.0f};
                    }
                }
                model.triangles.push_back(tri);
            }
        }
    }
    model.loaded = !model.triangles.empty();
    return model.loaded;
}

// ---------------- Trajectory Loader ----------------
static bool loadTrajectories(const std::string& path, std::vector<Trajectory>& tracks) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    tracks.clear();

    std::string tag;
    int count = 0;
    if (!(in >> tag >> count) || tag != "TRACK_COUNT") return false;

    for (int k = 0; k < count; ++k) {
        Trajectory tr;
        int n = 0;
        if (!(in >> tag >> tr.class_name >> tr.filename >> n >> tr.fs) || tag != "TRACK") break;
        tr.samples.resize(n);
        for (int i = 0; i < n; ++i) {
            Sample& s = tr.samples[i];
            in >> s.t >> s.pos.x >> s.pos.y >> s.pos.z
               >> s.pitch >> s.yaw >> s.roll
               >> s.acc_g.x >> s.acc_g.y >> s.acc_g.z;
        }
        tracks.push_back(std::move(tr));
    }
    return !tracks.empty();
}

// ---------------- Screenshot BMP Export ----------------
static bool saveScreenshotBMP(const std::string& path) {
    int w = g_win_w;
    int h = g_win_h;
    int row_stride = ((w * 3 + 3) / 4) * 4;
    std::vector<unsigned char> pixels(row_stride * h, 0);

    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_BGR_EXT, GL_UNSIGNED_BYTE, pixels.data());

    BITMAPFILEHEADER bfh{};
    BITMAPINFOHEADER bih{};
    bfh.bfType = 0x4D42; // 'BM'
    bfh.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
    bfh.bfSize = bfh.bfOffBits + static_cast<DWORD>(pixels.size());

    bih.biSize = sizeof(BITMAPINFOHEADER);
    bih.biWidth = w;
    bih.biHeight = h;
    bih.biPlanes = 1;
    bih.biBitCount = 24;
    bih.biCompression = BI_RGB;
    bih.biSizeImage = static_cast<DWORD>(pixels.size());

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(&bfh), sizeof(bfh));
    out.write(reinterpret_cast<const char*>(&bih), sizeof(bih));
    out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
    return true;
}

// ---------------- 3D Drawing Routines ----------------
static void drawText2D(float x, float y, const std::string& text) {
    glRasterPos2f(x, y);
    glPushAttrib(GL_LIST_BIT);
    glListBase(g_font_base - 32);
    glCallLists(static_cast<GLsizei>(text.size()), GL_UNSIGNED_BYTE, text.c_str());
    glPopAttrib();
}

static void drawSphere(const Vec3& c, float radius, float r, float g, float b) {
    glPushMatrix();
    glTranslatef(c.x, c.y, c.z);
    glDisable(GL_LIGHTING);
    glColor3f(r, g, b);
    GLUquadric* q = gluNewQuadric();
    gluSphere(q, radius, 16, 12);
    gluDeleteQuadric(q);
    glPopMatrix();
}

static void drawGridAndAxes() {
    glDisable(GL_LIGHTING);
    float y_floor = -2.35f;

    // Subtle ground grid
    glLineWidth(1.0f);
    glBegin(GL_LINES);
    for (int i = -6; i <= 6; ++i) {
        float c = (i == 0) ? 0.30f : 0.19f;
        glColor3f(c, c + 0.02f, c + 0.05f);
        glVertex3f(static_cast<float>(i) * 0.6f, y_floor, -3.6f);
        glVertex3f(static_cast<float>(i) * 0.6f, y_floor,  3.6f);
        glVertex3f(-3.6f, y_floor, static_cast<float>(i) * 0.6f);
        glVertex3f( 3.6f, y_floor, static_cast<float>(i) * 0.6f);
    }
    glEnd();

    // Coordinate axes at origin
    glLineWidth(2.2f);
    glBegin(GL_LINES);
    // X (Red)
    glColor3f(0.95f, 0.30f, 0.30f);
    glVertex3f(0, 0, 0); glVertex3f(1.2f, 0, 0);
    // Y (Green)
    glColor3f(0.30f, 0.90f, 0.40f);
    glVertex3f(0, 0, 0); glVertex3f(0, 1.2f, 0);
    // Z (Blue)
    glColor3f(0.30f, 0.60f, 0.98f);
    glVertex3f(0, 0, 0); glVertex3f(0, 0, 1.2f);
    glEnd();
}

static Sample sampleAtTime(const Trajectory& tr, float t_sec, int& out_idx) {
    if (tr.samples.empty()) {
        out_idx = 0;
        return Sample{};
    }
    float max_t = tr.samples.back().t;
    if (max_t <= 1e-5f) {
        out_idx = 0;
        return tr.samples[0];
    }
    float t_clamped = std::fmod(std::max(0.0f, t_sec), max_t);
    float fidx = t_clamped * tr.fs;
    int i0 = std::clamp(static_cast<int>(std::floor(fidx)), 0, static_cast<int>(tr.samples.size()) - 1);
    int i1 = std::min(i0 + 1, static_cast<int>(tr.samples.size()) - 1);
    float alpha = fidx - static_cast<float>(i0);
    out_idx = i0;

    const Sample& a = tr.samples[i0];
    const Sample& b = tr.samples[i1];
    Sample res;
    res.t = t_clamped;
    res.pos = lerp3(a.pos, b.pos, alpha);
    res.pitch = a.pitch + (b.pitch - a.pitch) * alpha;
    res.yaw = a.yaw + (b.yaw - a.yaw) * alpha;
    res.roll = a.roll + (b.roll - a.roll) * alpha;
    res.acc_g = lerp3(a.acc_g, b.acc_g, alpha);
    return res;
}

static void drawTrajectory(const Trajectory& tr, int cur_idx, const Sample& cur_s) {
    if (tr.samples.size() < 2) return;
    glDisable(GL_LIGHTING);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    int n = static_cast<int>(tr.samples.size());

    // 1. Full trajectory preview (semi-transparent)
    if (g_show_full_traj) {
        glLineWidth(2.0f);
        glBegin(GL_LINE_STRIP);
        for (int i = 0; i < n; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(n - 1);
            float r, g, b;
            turboColor(u, r, g, b);
            glColor4f(r, g, b, 0.38f);
            const Vec3& p = tr.samples[i].pos;
            glVertex3f(p.x, p.y, p.z);
        }
        glEnd();
    }

    // 2. Active traveled path (bright solid)
    glLineWidth(3.8f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i <= cur_idx; ++i) {
        float u = static_cast<float>(i) / static_cast<float>(n - 1);
        float r, g, b;
        turboColor(u, r, g, b);
        glColor4f(r, g, b, 0.96f);
        const Vec3& p = tr.samples[i].pos;
        glVertex3f(p.x, p.y, p.z);
    }
    {
        float u = static_cast<float>(cur_idx) / static_cast<float>(n - 1);
        float r, g, b;
        turboColor(u, r, g, b);
        glColor4f(r, g, b, 1.0f);
        glVertex3f(cur_s.pos.x, cur_s.pos.y, cur_s.pos.z);
    }
    glEnd();

    // 3. Start (green) and End (red) markers
    drawSphere(tr.samples.front().pos, 0.085f, 0.10f, 0.92f, 0.35f);
    drawSphere(tr.samples.back().pos, 0.085f, 0.95f, 0.22f, 0.22f);

    // 4. Optional acceleration vector arrow from current position
    if (g_show_acc_vec) {
        Vec3 tip = {
            cur_s.pos.x + cur_s.acc_g.x * 0.65f,
            cur_s.pos.y + cur_s.acc_g.z * 0.65f,
            cur_s.pos.z + cur_s.acc_g.y * 0.65f
        };
        glLineWidth(2.8f);
        glBegin(GL_LINES);
        glColor4f(1.0f, 0.92f, 0.20f, 0.95f);
        glVertex3f(cur_s.pos.x, cur_s.pos.y, cur_s.pos.z);
        glVertex3f(tip.x, tip.y, tip.z);
        glEnd();
        drawSphere(tip, 0.045f, 1.0f, 0.92f, 0.20f);
    }

    glDisable(GL_BLEND);
}

static void drawCombModel(const Sample& s) {
    if (!g_comb.loaded) {
        drawSphere(s.pos, 0.16f, 0.95f, 0.65f, 0.25f);
        return;
    }

    glPushMatrix();
    glTranslatef(s.pos.x, s.pos.y, s.pos.z);
    glRotatef(s.yaw * RAD2DEG, 0.0f, 1.0f, 0.0f);
    glRotatef(s.pitch * RAD2DEG, 0.0f, 0.0f, 1.0f);
    glRotatef(s.roll * RAD2DEG, 1.0f, 0.0f, 0.0f);

    // Scale comb so it looks crisp and proportionate against the 3D trajectory
    float comb_scale = 0.95f;
    glScalef(comb_scale, comb_scale, comb_scale);

    glEnable(GL_LIGHTING);
    glEnable(GL_NORMALIZE);

    int last_mat = -1;
    glBegin(GL_TRIANGLES);
    for (const auto& tri : g_comb.triangles) {
        if (tri.mat_idx != last_mat) {
            glEnd();
            last_mat = tri.mat_idx;
            const Material& m = g_comb.materials[tri.mat_idx];
            GLfloat amb[4] = {m.kd[0] * 0.35f, m.kd[1] * 0.35f, m.kd[2] * 0.35f, 1.0f};
            GLfloat dif[4] = {m.kd[0], m.kd[1], m.kd[2], 1.0f};
            GLfloat spc[4] = {m.ks[0], m.ks[1], m.ks[2], 1.0f};
            glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, amb);
            glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, dif);
            glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, spc);
            glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, m.ns);
            glBegin(GL_TRIANGLES);
        }
        for (int k = 0; k < 3; ++k) {
            glNormal3f(tri.n[k].x, tri.n[k].y, tri.n[k].z);
            glVertex3f(tri.v[k].x, tri.v[k].y, tri.v[k].z);
        }
    }
    glEnd();
    glPopMatrix();
}

static void drawHUD(const Trajectory& tr, int cur_idx, const Sample& cur_s) {
    glDisable(GL_LIGHTING);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(0, g_win_w, 0, g_win_h, -1, 1);

    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    // Top-left info panel
    glColor4f(0.06f, 0.08f, 0.12f, 0.80f);
    glBegin(GL_QUADS);
    glVertex2f(14, g_win_h - 14);
    glVertex2f(980, g_win_h - 14);
    glVertex2f(980, g_win_h - 146);
    glVertex2f(14, g_win_h - 146);
    glEnd();

    glColor3f(0.95f, 0.85f, 0.45f);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "UCI ADL 3D Trajectory & Blender Comb Animation (OpenGL)");
    drawText2D(24, g_win_h - 34, buf);

    glColor3f(0.92f, 0.96f, 1.0f);
    std::snprintf(buf, sizeof(buf), "Class [%d/%d]: %s   |   File: %s",
                  g_track_idx + 1, static_cast<int>(g_tracks.size()),
                  tr.class_name.c_str(), tr.filename.c_str());
    drawText2D(24, g_win_h - 58, buf);

    float max_t = tr.samples.empty() ? 1.0f : tr.samples.back().t;
    std::snprintf(buf, sizeof(buf), "Time: %.2f / %.2f s   |   Sample: %d/%d   |   Speed: %.2fx  [%s]",
                  cur_s.t, max_t, cur_idx + 1, static_cast<int>(tr.samples.size()),
                  g_speed, g_playing ? "PLAY" : "PAUSE");
    drawText2D(24, g_win_h - 80, buf);

    std::snprintf(buf, sizeof(buf), "Accel (g): Ax=%+.2f  Ay=%+.2f  Az=%+.2f   |   Mesh: %d tris",
                  cur_s.acc_g.x, cur_s.acc_g.y, cur_s.acc_g.z,
                  static_cast<int>(g_comb.triangles.size()));
    drawText2D(24, g_win_h - 102, buf);

    glColor3f(0.68f, 0.78f, 0.88f);
    drawText2D(24, g_win_h - 128,
               "Keys: [1-6] Class | [Space] Play | [Left/Right] Step | [+/-] Speed | [T] Trail | [V] AccVec | [R] Reset | [F12] Shot");

    // Bottom timeline bar
    float bar_x0 = 20.0f, bar_x1 = g_win_w - 380.0f;
    float bar_y0 = 20.0f, bar_y1 = 32.0f;
    float prog = (max_t > 1e-5f) ? std::clamp(cur_s.t / max_t, 0.0f, 1.0f) : 0.0f;
    glColor4f(0.14f, 0.18f, 0.24f, 0.85f);
    glBegin(GL_QUADS);
    glVertex2f(bar_x0, bar_y0); glVertex2f(bar_x1, bar_y0);
    glVertex2f(bar_x1, bar_y1); glVertex2f(bar_x0, bar_y1);
    glEnd();

    glColor4f(0.20f, 0.78f, 0.96f, 0.95f);
    float px = bar_x0 + (bar_x1 - bar_x0) * prog;
    glBegin(GL_QUADS);
    glVertex2f(bar_x0, bar_y0); glVertex2f(px, bar_y0);
    glVertex2f(px, bar_y1);     glVertex2f(bar_x0, bar_y1);
    glEnd();

    // Bottom-right real-time accelerometer oscilloscope
    float ox0 = g_win_w - 355.0f, ox1 = g_win_w - 16.0f;
    float oy0 = 16.0f, oy1 = 152.0f;
    glColor4f(0.06f, 0.08f, 0.12f, 0.82f);
    glBegin(GL_QUADS);
    glVertex2f(ox0, oy0); glVertex2f(ox1, oy0);
    glVertex2f(ox1, oy1); glVertex2f(ox0, oy1);
    glEnd();

    glColor3f(0.80f, 0.88f, 0.96f);
    drawText2D(ox0 + 8, oy1 - 16, "Wrist Accelerometer (Ax=R, Ay=G, Az=B)");

    float plot_y0 = oy0 + 10.0f, plot_y1 = oy1 - 24.0f;
    float plot_yc = 0.5f * (plot_y0 + plot_y1);
    float plot_amp = 0.45f * (plot_y1 - plot_y0) / 1.6f; // +-1.6g range

    // Zero line
    glColor4f(0.35f, 0.40f, 0.48f, 0.6f);
    glLineWidth(1.0f);
    glBegin(GL_LINES);
    glVertex2f(ox0 + 6, plot_yc);
    glVertex2f(ox1 - 6, plot_yc);
    glEnd();

    if (tr.samples.size() > 1) {
        int n = static_cast<int>(tr.samples.size());
        float cols[3][3] = {{0.98f, 0.35f, 0.35f}, {0.35f, 0.92f, 0.45f}, {0.35f, 0.68f, 1.0f}};
        for (int axis = 0; axis < 3; ++axis) {
            glColor3fv(cols[axis]);
            glLineWidth(1.4f);
            glBegin(GL_LINE_STRIP);
            for (int i = 0; i < n; ++i) {
                float u = static_cast<float>(i) / static_cast<float>(n - 1);
                float x = (ox0 + 6.0f) + u * (ox1 - ox0 - 12.0f);
                float val = (axis == 0) ? tr.samples[i].acc_g.x
                          : (axis == 1) ? tr.samples[i].acc_g.y
                                        : tr.samples[i].acc_g.z;
                float y = std::clamp(plot_yc + val * plot_amp, plot_y0, plot_y1);
                glVertex2f(x, y);
            }
            glEnd();
        }
        // Current time cursor line
        float cx = (ox0 + 6.0f) + prog * (ox1 - ox0 - 12.0f);
        glColor3f(1.0f, 0.95f, 0.30f);
        glLineWidth(1.8f);
        glBegin(GL_LINES);
        glVertex2f(cx, plot_y0);
        glVertex2f(cx, plot_y1);
        glEnd();
    }

    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();

    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
}

static void renderScene() {
    glViewport(0, 0, g_win_w, g_win_h);
    glClearColor(0.085f, 0.105f, 0.145f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    float aspect = (g_win_h > 0) ? static_cast<float>(g_win_w) / static_cast<float>(g_win_h) : 1.6f;
    gluPerspective(44.0, aspect, 0.1, 100.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    float yaw_r = g_cam_yaw * PI / 180.0f;
    float pitch_r = g_cam_pitch * PI / 180.0f;
    float ex = g_cam_target.x + g_cam_dist * std::cos(pitch_r) * std::cos(yaw_r);
    float ey = g_cam_target.y + g_cam_dist * std::sin(pitch_r);
    float ez = g_cam_target.z + g_cam_dist * std::cos(pitch_r) * std::sin(yaw_r);

    gluLookAt(ex, ey, ez, g_cam_target.x, g_cam_target.y, g_cam_target.z, 0.0, 1.0, 0.0);

    // Studio 2-light setup
    GLfloat l0_pos[4] = {4.0f, 6.0f, 5.0f, 1.0f};
    GLfloat l0_dif[4] = {0.95f, 0.92f, 0.88f, 1.0f};
    GLfloat l0_spc[4] = {0.80f, 0.80f, 0.80f, 1.0f};
    GLfloat l0_amb[4] = {0.22f, 0.24f, 0.28f, 1.0f};
    glLightfv(GL_LIGHT0, GL_POSITION, l0_pos);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, l0_dif);
    glLightfv(GL_LIGHT0, GL_SPECULAR, l0_spc);
    glLightfv(GL_LIGHT0, GL_AMBIENT, l0_amb);

    GLfloat l1_pos[4] = {-5.0f, 3.0f, -4.0f, 1.0f};
    GLfloat l1_dif[4] = {0.42f, 0.52f, 0.68f, 1.0f};
    glLightfv(GL_LIGHT1, GL_POSITION, l1_pos);
    glLightfv(GL_LIGHT1, GL_DIFFUSE, l1_dif);

    drawGridAndAxes();

    if (!g_tracks.empty()) {
        const Trajectory& tr = g_tracks[g_track_idx];
        int cur_idx = 0;
        Sample cur_s = sampleAtTime(tr, g_time_sec, cur_idx);
        drawTrajectory(tr, cur_idx, cur_s);
        drawCombModel(cur_s);
        drawHUD(tr, cur_idx, cur_s);
    }

    if (!g_auto_screenshot_path.empty()) {
        saveScreenshotBMP(g_auto_screenshot_path);
    }

    SwapBuffers(g_hdc);
}

// ---------------- Win32 Window & OpenGL Context ----------------
static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_SIZE:
        g_win_w = std::max(1, static_cast<int>(LOWORD(lParam)));
        g_win_h = std::max(1, static_cast<int>(HIWORD(lParam)));
        return 0;
    case WM_LBUTTONDOWN:
        g_dragging_left = true;
        g_last_mx = GET_X_LPARAM(lParam);
        g_last_my = GET_Y_LPARAM(lParam);
        SetCapture(hwnd);
        return 0;
    case WM_LBUTTONUP:
        g_dragging_left = false;
        ReleaseCapture();
        return 0;
    case WM_RBUTTONDOWN:
        g_dragging_right = true;
        g_last_mx = GET_X_LPARAM(lParam);
        g_last_my = GET_Y_LPARAM(lParam);
        SetCapture(hwnd);
        return 0;
    case WM_RBUTTONUP:
        g_dragging_right = false;
        ReleaseCapture();
        return 0;
    case WM_MOUSEMOVE: {
        int mx = GET_X_LPARAM(lParam);
        int my = GET_Y_LPARAM(lParam);
        int dx = mx - g_last_mx;
        int dy = my - g_last_my;
        g_last_mx = mx;
        g_last_my = my;
        if (g_dragging_left) {
            g_cam_yaw += dx * 0.45f;
            g_cam_pitch = std::clamp(g_cam_pitch + dy * 0.40f, -85.0f, 85.0f);
        } else if (g_dragging_right) {
            float pan = g_cam_dist * 0.0018f;
            float yr = g_cam_yaw * PI / 180.0f;
            g_cam_target.x += (-std::sin(yr) * dx) * pan;
            g_cam_target.z += ( std::cos(yr) * dx) * pan;
            g_cam_target.y += dy * pan;
        }
        return 0;
    }
    case WM_MOUSEWHEEL: {
        int delta = GET_WHEEL_DELTA_WPARAM(wParam);
        g_cam_dist = std::clamp(g_cam_dist * (delta > 0 ? 0.90f : 1.11f), 1.5f, 20.0f);
        return 0;
    }
    case WM_KEYDOWN:
        if (wParam == VK_ESCAPE) {
            PostQuitMessage(0);
        } else if (wParam == VK_SPACE) {
            g_playing = !g_playing;
        } else if (wParam >= '1' && wParam <= '6') {
            int idx = static_cast<int>(wParam - '1');
            if (idx < static_cast<int>(g_tracks.size())) {
                g_track_idx = idx;
                g_time_sec = 0.0f;
            }
        } else if (wParam == VK_RIGHT) {
            g_playing = false;
            g_time_sec += 1.0f / 32.0f;
        } else if (wParam == VK_LEFT) {
            g_playing = false;
            g_time_sec = std::max(0.0f, g_time_sec - 1.0f / 32.0f);
        } else if (wParam == VK_OEM_PLUS || wParam == VK_ADD) {
            g_speed = std::min(3.0f, g_speed + 0.25f);
        } else if (wParam == VK_OEM_MINUS || wParam == VK_SUBTRACT) {
            g_speed = std::max(0.25f, g_speed - 0.25f);
        } else if (wParam == 'T') {
            g_show_full_traj = !g_show_full_traj;
        } else if (wParam == 'V') {
            g_show_acc_vec = !g_show_acc_vec;
        } else if (wParam == 'R') {
            g_cam_yaw = -38.0f;
            g_cam_pitch = 22.0f;
            g_cam_dist = 6.2f;
            g_cam_target = {0.0f, 0.0f, 0.0f};
        } else if (wParam == VK_F12) {
            saveScreenshotBMP("opengl_screenshot.bmp");
        }
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

static void initOpenGL() {
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_LIGHT1);
    glEnable(GL_LINE_SMOOTH);
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);
    glShadeModel(GL_SMOOTH);

    HFONT font = CreateFontA(
        -15, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FF_DONTCARE | DEFAULT_PITCH, "Consolas");
    HFONT old_font = static_cast<HFONT>(SelectObject(g_hdc, font));
    g_font_base = glGenLists(96);
    wglUseFontBitmapsA(g_hdc, 32, 96, g_font_base);
    SelectObject(g_hdc, old_font);
    DeleteObject(font);
}

int main(int argc, char** argv) {
    // Resolve paths relative to executable directory
    char exe_buf[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
    std::string base_dir = getDirOf(exe_buf);

    std::string obj_path = base_dir + "models\\comb_model.obj";
    std::string traj_path = base_dir + "trajectories_opengl.txt";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--screenshot" && i + 1 < argc) {
            g_auto_screenshot_path = argv[++i];
        } else if (arg == "--time" && i + 1 < argc) {
            g_auto_screenshot_t = std::stof(argv[++i]);
        } else if (arg == "--track" && i + 1 < argc) {
            g_track_idx = std::max(0, std::stoi(argv[++i]));
        }
    }

    if (!loadObj(obj_path, g_comb)) {
        std::cerr << "[WARN] Could not load OBJ: " << obj_path << "\n";
    } else {
        std::cout << "[OpenGL] Loaded Blender comb OBJ: " << g_comb.triangles.size()
                  << " triangles, " << g_comb.materials.size() << " materials.\n";
    }

    if (!loadTrajectories(traj_path, g_tracks)) {
        std::cerr << "[ERROR] Could not load trajectories: " << traj_path << "\n";
        return 1;
    }
    if (g_track_idx >= static_cast<int>(g_tracks.size())) g_track_idx = 0;
    std::cout << "[OpenGL] Loaded " << g_tracks.size() << " trajectories. Active: "
              << g_tracks[g_track_idx].class_name << "\n";

    HINSTANCE hInst = GetModuleHandleA(nullptr);
    WNDCLASSA wc{};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "Lab7ADLOpenGLWindow";
    RegisterClassA(&wc);

    g_hwnd = CreateWindowExA(
        0, wc.lpszClassName,
        "Lab 7: UCI ADL Trajectory & Blender 3D Comb Animation (OpenGL)",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, g_win_w, g_win_h,
        nullptr, nullptr, hInst, nullptr);

    g_hdc = GetDC(g_hwnd);
    PIXELFORMATDESCRIPTOR pfd{};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    pfd.cDepthBits = 24;
    int pf = ChoosePixelFormat(g_hdc, &pfd);
    SetPixelFormat(g_hdc, pf, &pfd);

    g_hglrc = wglCreateContext(g_hdc);
    wglMakeCurrent(g_hdc, g_hglrc);
    initOpenGL();

    if (!g_auto_screenshot_path.empty()) {
        g_time_sec = (g_auto_screenshot_t >= 0.0f) ? g_auto_screenshot_t : 2.8f;
        renderScene();
        renderScene();
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(g_hglrc);
        ReleaseDC(g_hwnd, g_hdc);
        DestroyWindow(g_hwnd);
        return 0;
    }

    LARGE_INTEGER freq, t_prev, t_now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t_prev);

    MSG msg{};
    bool running = true;
    while (running) {
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }

        QueryPerformanceCounter(&t_now);
        float dt = static_cast<float>(t_now.QuadPart - t_prev.QuadPart) / static_cast<float>(freq.QuadPart);
        t_prev = t_now;
        dt = std::min(dt, 0.05f);

        if (g_playing) {
            g_time_sec += dt * g_speed;
        }
        renderScene();
        Sleep(10);
    }

    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(g_hglrc);
    ReleaseDC(g_hwnd, g_hdc);
    return 0;
}
