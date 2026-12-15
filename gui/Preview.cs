using System;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Media3D;

// Only reads the single, tightly packed mesh emitted by native/main.cpp.
internal sealed class Preview
{
    readonly Viewport3D view;
    readonly FrameworkElement pad;
    readonly OrthographicCamera camera = new OrthographicCamera();
    Point last;
    double azimuth, elevation, zoom;

    public Preview(Viewport3D view, FrameworkElement pad)
    {
        this.view = view;
        this.pad = pad;
        view.Camera = camera;
        pad.MouseLeftButtonDown += (s,e) => { last = e.GetPosition(pad); pad.CaptureMouse(); };
        pad.MouseLeftButtonUp += (s,e) => pad.ReleaseMouseCapture();
        pad.MouseMove += (s,e) => {
            if (!pad.IsMouseCaptured) return;
            Point p = e.GetPosition(pad);
            azimuth -= (p.X - last.X) * .012;
            elevation = Math.Max(-1.53, Math.Min(1.53, elevation + (p.Y - last.Y) * .012));
            last = p;
            UpdateCamera();
        };
        pad.MouseWheel += (s,e) => {
            zoom = Math.Max(.4, Math.Min(5, zoom * Math.Pow(1.12, e.Delta / 120.0)));
            UpdateCamera();
        };
        view.SizeChanged += delegate { UpdateCamera(); };
        Reset();
    }

    void UpdateCamera()
    {
        Vector3D eye = new Vector3D(Math.Cos(azimuth)*Math.Cos(elevation),
            Math.Sin(azimuth)*Math.Cos(elevation), Math.Sin(elevation));
        camera.Position = (Point3D)(eye * 4);
        camera.LookDirection = -eye;
        camera.UpDirection = new Vector3D(0,0,1);
        camera.Width = 2.65 * Math.Max(1, view.ActualWidth / Math.Max(1, view.ActualHeight)) / zoom;
    }

    public void Reset() { azimuth = -.45; elevation = .25; zoom = 1; UpdateCamera(); }
    public void Clear() { view.Children.Clear(); pad.IsEnabled = false; }

    sealed class Accessor { public int count { get; set; } }
    sealed class Header { public Accessor[] accessors { get; set; } }

    public void Show(string file)
    {
        MeshGeometry3D mesh = new MeshGeometry3D();
        using (var reader = new BinaryReader(File.OpenRead(file))) {
            if (reader.ReadUInt32() != 0x46546c67 || reader.ReadInt32() != 2 ||
                reader.ReadUInt32() != reader.BaseStream.Length) throw new InvalidDataException();
            int length = reader.ReadInt32();
            if (length <= 0 || length > 65536 || reader.ReadUInt32() != 0x4e4f534a) throw new InvalidDataException();
            string text = Encoding.UTF8.GetString(reader.ReadBytes(length));
            var attrs = new JavaScriptSerializer().Deserialize<Header>(text).accessors;
            int vertices = attrs[0].count, indices = attrs[3].count;
            if (vertices < 3 || indices < 3 || indices % 3 != 0 || reader.ReadUInt32() != 36L*vertices + 4L*indices ||
                reader.ReadUInt32() != 0x004e4942) throw new InvalidDataException();
            if (indices > 900000) throw new InvalidOperationException("Mesh too large for the lightweight preview.");
            mesh.Positions = new Point3DCollection(vertices);
            mesh.Normals = new Vector3DCollection(vertices);
            mesh.TriangleIndices = new Int32Collection(indices);
            for (int i=0; i<vertices; ++i)
                mesh.Positions.Add(new Point3D(reader.ReadSingle(),reader.ReadSingle(),reader.ReadSingle()));
            for (int i=0; i<vertices; ++i)
                mesh.Normals.Add(new Vector3D(reader.ReadSingle(),reader.ReadSingle(),reader.ReadSingle()));
            reader.BaseStream.Seek(12L*vertices, SeekOrigin.Current); // skip colors for the clay preview
            for (int i=0; i<indices; ++i) {
                int index = reader.ReadInt32();
                if (index < 0 || index >= vertices) throw new InvalidDataException();
                mesh.TriangleIndices.Add(index);
            }
        }
        mesh.Freeze();
        Rect3D b = mesh.Bounds;
        var transform = Matrix3D.Identity;
        transform.Translate(new Vector3D(-b.X-b.SizeX/2, -b.Y-b.SizeY/2, -b.Z-b.SizeZ/2));
        double k = 2 / Math.Max(b.SizeX, Math.Max(b.SizeY,b.SizeZ));
        transform.Scale(new Vector3D(k,k,k));
        var material = new DiffuseMaterial(new SolidColorBrush(Color.FromRgb(151,190,179)));
        var model = new GeometryModel3D(mesh,material) { Transform = new MatrixTransform3D(transform), BackMaterial = material };
        var group = new Model3DGroup();
        group.Children.Add(new AmbientLight(Color.FromRgb(82,88,96)));
        group.Children.Add(new DirectionalLight(Color.FromRgb(206,203,192), new Vector3D(-1,.8,-1.6)));
        group.Children.Add(new DirectionalLight(Color.FromRgb(112,126,144), new Vector3D(1,-.6,-.2)));
        group.Children.Add(model);
        group.Freeze();
        Clear();
        view.Children.Add(new ModelVisual3D { Content = group });
        pad.IsEnabled = true;
        Reset();
    }
}
