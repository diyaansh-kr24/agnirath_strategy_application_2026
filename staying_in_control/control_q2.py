import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import gymnasium as gym

def render_cartpole(state_history, save_path="cartpole.mp4"):

    """
    Animates the CartPole simulation using the Agnirath color scheme.
    state_history: array-like of shape (N, 4) containing [x, x_dot, theta, theta_dot] for each frame.
    """
    # Agnirath Branding Colors
    c_orange = '#E87722'
    c_dark   = '#0D0D0D'
    c_gray   = '#555555'

    # Setup Figure
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=c_dark)
    ax.set_facecolor(c_dark)
    
    # Standard CartPole limits
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-0.5, 1.5)
    ax.axis('off') 

    # Draw the track
    ax.axhline(0, color=c_gray, linewidth=4, zorder=0)

    # Dimensions
    cart_w, cart_h = 0.6, 0.3
    pole_len = 1.0

    # Initialize drawing elements
    cart = Rectangle((-cart_w/2, -cart_h/2), cart_w, cart_h, 
                     facecolor=c_gray, edgecolor=c_orange, lw=2.5, zorder=1)
    ax.add_patch(cart)
    
    pole, = ax.plot([], [], color=c_orange, lw=7, solid_capstyle='round', zorder=2)
    pivot, = ax.plot([], [], 'o', color='white', markersize=8, zorder=3)

    def update(frame):
        # Unpack the state at the current frame
        x, x_dot, theta, theta_dot = state_history[frame]
        
        # 1. Move the Cart
        cart.set_xy((x - cart_w/2, -cart_h/2))
        
        # 2. Move the Pole (theta = 0 is perfectly upright)
        px = [x, x + pole_len * np.sin(theta)]
        py = [0, pole_len * np.cos(theta)]
        pole.set_data(px, py)
        
        # 3. Move the Pivot joint
        pivot.set_data([x], [0])
        
        return cart, pole, pivot

    # Create the animation (50 fps -> 20ms interval)
    ani = animation.FuncAnimation(fig, update, frames=len(state_history), 
                                  interval=20, blit=True)
    
    # Uncomment below to save as an MP4 (requires ffmpeg installed)
    # ani.save(save_path, fps=50, extra_args=['-vcodec', 'libx264'])
    
    plt.tight_layout()
    plt.show()

def get_pid_action(state, error_sum, kp = 100, ki = 1, kd = 20):
    x, x_dot, theta, theta_dot = state
    error = theta

    error_sum += error 
    action_value = kp*error + ki*error_sum + kd*theta_dot

    action = 1 if action_value > 0 else 0
    return action, error_sum, error

if __name__ == "__main__":
    env = gym.make('CartPole-v1')
    state, info = env.reset(seed=42)

    state_history = []
    terminated = False 
    truncated = False 

    error_sum = 0
    last_error = 0

    while not(terminated or truncated):
        state_history.append(state)
        action, error_sum, last_error = get_pid_action(state, error_sum, kp= 500, ki=1, kd=20)
    
        state, reward, terminated, truncated, info = env.step(action)

    env.close()

    print(f"Simulation ended after {len(state_history)} frames.")
    print("Rendering the animation")

    render_cartpole(state_history)