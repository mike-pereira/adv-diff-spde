#%%
import plotly.graph_objects as go


def plot_sim_sphere(x_krig_CG,nodeMat,triMat):

    frames = []
    N = nodeMat.shape[0]
    Nt=x_krig_CG.shape[0] // N   # number of time steps
    vmin = x_krig_CG.min().item()
    vmax = x_krig_CG.max().item()
    # --- mesh ---
    x = nodeMat[:, 0]
    y = nodeMat[:, 1]
    z = nodeMat[:, 2]

    i = triMat[:, 0]
    j = triMat[:, 1]
    k = triMat[:, 2]


    fig = go.Figure(data=[
        go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            intensity=x_krig_CG[:N],
            colorscale='Viridis'
        )
    ])

    for t in range(Nt):
        frames.append(
            go.Frame(
                data=[
                    go.Mesh3d(
                        x=x, y=y, z=z,
                        i=i, j=j, k=k,
                        intensity=x_krig_CG[t*N:(t+1)*N],
                        cmin=vmin,
                        cmax=vmax,
                    )
                ],
                name=str(t)
            )
        )

    fig.frames = frames

    fig.update_layout(
        scene_aspectmode="data",

        updatemenus=[dict(
            type="buttons",
            showactive=False,
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[None,
                        {"frame": {"duration": 80, "redraw": True},
                        "fromcurrent": True}]
                ),
                dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[[None],
                        {"frame": {"duration": 0}, "mode": "immediate"}]
                )
            ]
        )],

        sliders=[{
            "steps": [
                {
                    "args": [[str(t)],
                            {"frame": {"duration": 0, "redraw": True},
                            "mode": "immediate"}],
                    "label": str(t),
                    "method": "animate",
                }
                for t in range(Nt)
            ]
        }]
    )

    fig.show()
# %%
