function traj = drawTrajectory()
    figure('Name','Draw trajectory (click + drag)','NumberTitle','off');
    axis equal
    grid on
    hold on
    xlabel('X')
    ylabel('Y')

    traj.x = [];
    traj.y = [];
    traj.t = [];

    set(gcf,'WindowButtonDownFcn',@mouseDown);
    set(gcf,'WindowButtonUpFcn',@mouseUp);
    set(gcf,'WindowButtonMotionFcn',@mouseMove);

    drawing = false;
    t0 = tic;

    uiwait(gcf);   % Wait until figure is closed

    function mouseDown(~,~)
        drawing = true;
    end

    function mouseUp(~,~)
        drawing = false;
    end

    function mouseMove(~,~)
        if drawing
            cp = get(gca,'CurrentPoint');
            traj.x(end+1) = cp(1,1);
            traj.y(end+1) = cp(1,2);
            traj.t(end+1) = toc(t0);

            plot(traj.x(end), traj.y(end), 'r.');
            drawnow limitrate
        end
    end
end