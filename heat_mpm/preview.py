import ctypes
import os

import glfw
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import OpenGL.GL.shaders as shaders
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DYNAMIC_DRAW,
    GL_FALSE,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_LINK_STATUS,
    GL_PACK_ALIGNMENT,
    GL_POINTS,
    GL_PROGRAM_POINT_SIZE,
    GL_RGB,
    GL_TRUE,
    GL_UNSIGNED_BYTE,
    GL_VERTEX_SHADER,
    glAttachShader,
    glBindAttribLocation,
    glBindBuffer,
    glBindVertexArray,
    glBufferData,
    glClear,
    glClearColor,
    glCreateProgram,
    glDeleteShader,
    glDrawArrays,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetUniformLocation,
    glLinkProgram,
    glPixelStorei,
    glReadPixels,
    glUniform1f,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
    glViewport,
)
from PIL import Image


def init_gl(width, height):
    if not glfw.init():
        print("Failed to initialize GLFW")
        return None

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL_TRUE)

    window = glfw.create_window(width, height, "HeatMPM", None, None)
    if not window:
        print("Failed to create GLFW window")
        glfw.terminate()
        return None

    glfw.make_context_current(window)
    glViewport(0, 0, width, height)
    glEnable(GL_PROGRAM_POINT_SIZE)
    glEnable(GL_DEPTH_TEST)

    vertex_shader_source = """
    #version 330 core
    layout (location = 0) in vec3 aPos;
    layout (location = 1) in vec3 aColor;

    out vec3 particleColor;

    uniform mat4 projection;
    uniform mat4 view;
    uniform float pointSize;

    void main()
    {
        gl_Position = projection * view * vec4(aPos, 1.0);
        gl_PointSize = pointSize;
        particleColor = aColor;
    }
    """

    fragment_shader_source = """
    #version 330 core
    in vec3 particleColor;
    out vec4 FragColor;

    void main()
    {
        float r = length(gl_PointCoord - vec2(0.5));
        if (r > 0.5) discard;

        float shade = 1.0 - r * r;
        vec3 shaded_color = particleColor * shade;

        FragColor = vec4(shaded_color, 1.0);
    }
    """

    vertex_shader = shaders.compileShader(vertex_shader_source, GL_VERTEX_SHADER)
    fragment_shader = shaders.compileShader(fragment_shader_source, GL_FRAGMENT_SHADER)

    shader_program = glCreateProgram()
    glAttachShader(shader_program, vertex_shader)
    glAttachShader(shader_program, fragment_shader)

    glBindAttribLocation(shader_program, 0, "aPos")
    glBindAttribLocation(shader_program, 1, "aColor")

    glLinkProgram(shader_program)

    if not glGetProgramiv(shader_program, GL_LINK_STATUS):
        raise Exception(
            f"Shader program linking error: {glGetProgramInfoLog(shader_program).decode()}"
        )

    glDeleteShader(vertex_shader)
    glDeleteShader(fragment_shader)

    vao = glGenVertexArrays(1)
    vbo = glGenBuffers(1)

    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)

    stride = 6 * 4
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
    glEnableVertexAttribArray(1)

    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    glClearColor(0.1, 0.12, 0.15, 1.0)

    return window, shader_program, vao, vbo


def create_projection_matrix(width, height):
    if height == 0:
        height = 1
    aspect = width / height
    fov = np.radians(45.0)
    near = 0.1
    far = 100.0
    f = 1.0 / np.tan(fov / 2.0)
    # This creates a row-major matrix, suitable for numpy
    projection = np.array(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )
    return projection


def create_view_matrix(pos=[1.1, 1.1, 0.9], target=[0.5, 0.5, 0.5], up=[0.0, 0.0, 1.0]):
    camera_pos = np.array(pos, dtype=np.float32)
    camera_target = np.array(target, dtype=np.float32)
    camera_up = np.array(up, dtype=np.float32)

    f = camera_target - camera_pos
    f = f / np.linalg.norm(f)
    s = np.cross(f, camera_up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)

    # This creates a row-major LookAt matrix
    view = np.array(
        [
            [s[0], s[1], s[2], -np.dot(s, camera_pos)],
            [u[0], u[1], u[2], -np.dot(u, camera_pos)],
            [-f[0], -f[1], -f[2], np.dot(f, camera_pos)],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    return view


def render_particles(
    window, shader_program, vao, vbo, positions, colors, camera_pos, camera_target, camera_up
):
    if positions is None or len(positions) == 0:
        return

    interleaved_data = np.empty((len(positions), 6), dtype=np.float32)
    interleaved_data[:, 0:3] = positions
    interleaved_data[:, 3:6] = colors

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glUseProgram(shader_program)

    width, height = glfw.get_framebuffer_size(window)
    projection_matrix = create_projection_matrix(width, height)
    view_matrix = create_view_matrix(camera_pos, camera_target, camera_up)

    projection_loc = glGetUniformLocation(shader_program, "projection")
    glUniformMatrix4fv(projection_loc, 1, GL_TRUE, projection_matrix)  # GL_TRUE for row-major

    view_loc = glGetUniformLocation(shader_program, "view")
    glUniformMatrix4fv(view_loc, 1, GL_TRUE, view_matrix)  # GL_TRUE for row-major

    point_size_loc = glGetUniformLocation(shader_program, "pointSize")
    glUniform1f(point_size_loc, 5.0)

    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, interleaved_data.nbytes, interleaved_data, GL_DYNAMIC_DRAW)

    glDrawArrays(GL_POINTS, 0, len(positions))

    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)
    glUseProgram(0)


def map_temperature_to_color(particle_theta, cmap_name="plasma", vmin=None, vmax=None):
    particle_theta = np.asarray(particle_theta)

    if vmin is None:
        vmin = np.min(particle_theta)
    if vmax is None:
        vmax = np.max(particle_theta)

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    colormap = plt.get_cmap(cmap_name)

    rgba_colors = colormap(norm(particle_theta))  # shape: (N, 4)
    rgb_colors = rgba_colors[:, :3]

    return rgb_colors.astype(np.float32)


def save_framebuffer_as_image(width, height, frame, save_dir="./frames"):
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    data = glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE)
    image = Image.frombytes("RGB", (width, height), data)
    image = image.transpose(Image.FLIP_TOP_BOTTOM)

    os.makedirs(save_dir, exist_ok=True)
    image_path = os.path.join(save_dir, f"frame_{frame:06d}.png")
    image.save(image_path)


class Viewer:
    """Interactive particle-only preview."""

    def __init__(self, settings, output):
        self.settings = settings
        self.output = output / "render"
        self.output.mkdir(exist_ok=True)
        self.resources = init_gl(1280, 720)
        if not self.resources:
            raise RuntimeError("An OpenGL 3.3 display is required for --vis")
        self.window = self.resources[0]
        glfw.swap_interval(1)

    def closed(self):
        return glfw.window_should_close(self.window)

    def draw(self, sim):
        width, height = glfw.get_framebuffer_size(self.window)
        glfw.poll_events()
        if not width or not height:
            return
        glViewport(0, 0, width, height)
        cfg = self.settings
        state = sim.solver.mpm_state
        material = sim.solver.mpm_model.material.numpy()
        if cfg.get("color_map") == "temperature":
            colors = map_temperature_to_color(state.particle_theta.numpy(), vmin=250, vmax=320)
        elif cfg.get("color_map") == "bc":
            colors = np.array([[1, 0, 0], [0, 0, 1]])[state.particle_bc.numpy()]
        else:
            palette = np.array(
                [
                    [0.92, 0.45, 0.23],
                    [0.7, 0.7, 0.7],
                    [0.95, 0.84, 0.58],
                    [0.9, 0.6, 0.8],
                    [0.98, 0.98, 0.99],
                    [0.2, 0.8, 0.2],
                    [0.2, 0.5, 0.95],
                    [0.8, 0.6, 0.4],
                    [0.5, 0.5, 0.5],
                    [0.3, 0.3, 0.3],
                ]
            )
            colors = palette[material]
        active = material != 9
        render_particles(
            *self.resources,
            state.particle_x.numpy()[active],
            colors[active],
            cfg.get("camera_pos", [0.5, -0.1, 1.1]),
            cfg.get("camera_target", [0.5, 0.5, 0.5]),
            cfg.get("camera_up", [0.0, 0.0, 1.0]),
        )
        save_framebuffer_as_image(width, height, sim.frame_count - 1, self.output)
        glfw.swap_buffers(self.window)

    def close(self):
        glfw.destroy_window(self.window)
        glfw.terminate()
