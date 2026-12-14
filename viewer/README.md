# GLB Viewer

Open `index.html` directly in a browser that supports WebGL 2. Select or drop a self-contained GLB. The viewer never loads textures from the network.

To create an offline HTML file with a model included, run the following command from the repository root. Replace `work/model.glb` with your GLB and choose a new output filename.

```sh
python viewer/pack.py work/model.glb -o output/viewer/model.html
```

## Development

Node.js and npm are needed only to change the JavaScript or run the tests. `app.js` is the source. Rebuild `bundle.js` after changing the source so the page still opens directly.

```sh
npm --prefix viewer ci
npm --prefix viewer run build
npm --prefix viewer test
```

The tests create temporary GLBs with Python and trimesh from the repository’s environment. They use the installed Chrome and the GPU. Run `npm --prefix viewer test -- --pack-only` to test only packaging on a machine without a GPU. On macOS, the test browser runs with Metal. The Three.js license is in [THREE-LICENSE.txt](THREE-LICENSE.txt).
