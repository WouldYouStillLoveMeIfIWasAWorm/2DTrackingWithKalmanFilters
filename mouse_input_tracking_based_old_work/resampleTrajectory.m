function traj_u = resampleTrajectory(traj, dt)
    t0 = traj.t(1);
    t = traj.t - t0;

    t_uniform = 0:dt:t(end);

    traj_u.t = t_uniform;
    traj_u.x = interp1(t, traj.x, t_uniform, 'pchip');
    traj_u.y = interp1(t, traj.y, t_uniform, 'pchip');
end