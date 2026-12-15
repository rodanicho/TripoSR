using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Microsoft.Win32;

internal sealed class Studio
{
    readonly string root = AppDomain.CurrentDomain.BaseDirectory;
    readonly Window window;
    readonly Preview preview;
    readonly DispatcherTimer timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
    readonly Stopwatch clock = new Stopwatch();
    readonly TextBlock status, time;
    readonly ProgressBar progress;
    readonly Button generate;
    string source, result;
    Process worker;
    bool cancelled, closing;

    [STAThread]
    static void Main(string[] args)
    {
        try {
            var app = new Application();
            var studio = new Studio();
            if (args.Length == 1) studio.SelectImage(args[0]);
            app.Run(studio.window);
        } catch (Exception e) { MessageBox.Show(e.GetBaseException().Message, "Lowmem"); }
    }

    T Find<T>(string name) where T : class { return (T)window.FindName(name); }
    Button Button(string name) { return Find<Button>(name); }
    string Output { get { return Path.Combine(root, "output", "studio"); } }

    public Studio()
    {
        using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("Main.xaml"))
            window = (Window)XamlReader.Load(stream);
        window.Height = Math.Min(window.Height, SystemParameters.WorkArea.Height);
        window.Width = Math.Min(window.Width, SystemParameters.WorkArea.Width);
        preview = new Preview(Find<Viewport3D>("Viewport"), Find<Border>("Orbit"));
        status = Find<TextBlock>("Status");
        time = Find<TextBlock>("Time");
        progress = Find<ProgressBar>("Progress");
        generate = Button("Generate");
        Button("Choose").Click += Browse;
        Button("Change").Click += Browse;
        Button("Example").Click += delegate { SelectImage(Path.Combine(root, "examples", "chair.png")); };
        Button("Reset").Click += delegate { preview.Reset(); };
        Button("Folder").Click += delegate { Try(OpenFolder); };
        Button("Save").Click += delegate { Try(Save); };
        Button("Blender").Click += delegate { Try(OpenBlender); };
        generate.Click += async delegate {
            if (worker != null) Try(Cancel);
            else await Generate();
        };
        timer.Tick += delegate { time.Text = clock.Elapsed.ToString(@"mm\:ss"); };
        window.PreviewDragOver += (s,e) => {
            e.Effects = worker == null && e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy : DragDropEffects.None;
            e.Handled = true;
        };
        window.Drop += (s,e) => {
            if (worker != null) return;
            var files = e.Data.GetData(DataFormats.FileDrop) as string[];
            if (files != null && files.Length == 1) SelectImage(files[0]);
            else status.Text = "Drop one PNG or JPEG image at a time.";
        };
        window.Closing += (s,e) => {
            if (worker == null) return;
            e.Cancel = true;
            if (MessageBox.Show(window, "Stop generation and close Lowmem?", "Lowmem", MessageBoxButton.YesNo) == MessageBoxResult.Yes)
                Try(delegate { Cancel(); closing = true; });
        };
    }

    void Try(Action action)
    {
        try { action(); }
        catch (Exception e) { MessageBox.Show(window, e.GetBaseException().Message, "Lowmem", MessageBoxButton.OK, MessageBoxImage.Warning); }
    }

    void Browse(object sender, RoutedEventArgs args)
    {
        var dialog = new OpenFileDialog { Filter = "Images|*.png;*.jpg;*.jpeg", Title = "Choose one object" };
        if (dialog.ShowDialog(window) == true) SelectImage(dialog.FileName);
    }

    void ClearResult()
    {
        result = null;
        preview.Clear();
        Button("Save").IsEnabled = Button("Blender").IsEnabled = Button("Reset").IsEnabled = false;
        Find<Border>("Hint").Visibility = Visibility.Collapsed;
        Find<StackPanel>("Empty").Visibility = Visibility.Visible;
        Find<TextBlock>("EmptyText").Text = "Your model will appear here";
        progress.Value = 0;
        time.Text = "";
    }

    void SelectImage(string path)
    {
        Try(delegate {
            if (!Regex.IsMatch(path, @"\.(png|jpe?g)$", RegexOptions.IgnoreCase))
                throw new ArgumentException("Choose a PNG or JPEG image.");
            var bitmap = new BitmapImage();
            using (var stream = File.OpenRead(path)) {
                var frame = BitmapFrame.Create(stream, BitmapCreateOptions.DelayCreation, BitmapCacheOption.None);
                int width = frame.PixelWidth, height = frame.PixelHeight;
                if ((long)width * height > 32000000 || Math.Max(width,height) > 32768)
                    throw new ArgumentException("Please resize this image to 32 megapixels or less, with no side longer than 32,768 pixels.");
                stream.Position = 0;
                bitmap.BeginInit();
                bitmap.CacheOption = BitmapCacheOption.OnLoad;
                bitmap.StreamSource = stream;
                if (width >= height) bitmap.DecodePixelWidth = Math.Min(640, width);
                else bitmap.DecodePixelHeight = Math.Min(640, height);
                bitmap.EndInit();
                bitmap.Freeze();
            }
            ClearResult();
            source = Path.GetFullPath(path);
            Find<Image>("Photo").Source = bitmap;
            Find<TextBlock>("FileLabel").Text = Path.GetFileName(path);
            Find<StackPanel>("Prompt").Visibility = Visibility.Collapsed;
            Button("Change").Visibility = Visibility.Visible;
            generate.IsEnabled = true;
            status.Text = "Ready to generate. The colored GLB will be saved automatically.";
        });
    }

    void SetBusy(bool busy)
    {
        foreach (var name in new[] { "Choose", "Change", "Example", "Detail" }) Find<Control>(name).IsEnabled = !busy;
        generate.Content = busy ? "Cancel generation" : "Generate 3D";
        generate.IsEnabled = true;
        Find<TextBlock>("EmptyText").Text = busy ? "Building your model…" : "Your model will appear here";
        if (busy) { clock.Restart(); time.Text = "00:00"; timer.Start(); }
        else { clock.Stop(); timer.Stop(); }
    }

    void Cancel()
    {
        if (!worker.HasExited) {
            try { worker.Kill(); } catch (InvalidOperationException) { if (!worker.HasExited) throw; }
            cancelled = true;
            generate.IsEnabled = false;
            status.Text = "Stopping generation…";
        }
    }

    void Stage(string line)
    {
        if (cancelled) return;
        var block = Regex.Match(line, @"Transformer block (\d+)/(\d+)");
        var density = Regex.Match(line, @"Density sampling (\d+)%");
        if (line.StartsWith("Encoding image")) { progress.Value = 4; status.Text = "Encoding the image…"; }
        if (block.Success) {
            progress.Value = 15 + 68.0 * (int.Parse(block.Groups[1].Value)-1) / int.Parse(block.Groups[2].Value);
            status.Text = "Reconstructing shape  ·  " + line;
        }
        if (density.Success) { progress.Value = 83 + .15 * int.Parse(density.Groups[1].Value); status.Text = "Extracting the mesh  ·  " + line; }
    }

    sealed class Report {
        public int vertices { get; set; }
        public int faces { get; set; }
        public bool fixture { get; set; }
    }

    async Task Generate()
    {
        string engine = Path.Combine(root, "native", "bin", "lowmem.exe");
        string manifest = Path.Combine(root, "models", "onnx-fp32", "manifest.txt");
        string relative = Path.Combine("output", "studio", DateTime.Now.ToString("yyyyMMdd-HHmmss") + "-" + Guid.NewGuid().ToString("N").Substring(0,8));
        string folder = Path.Combine(root,relative);
        string input = Path.Combine(relative,"source" + Path.GetExtension(source).ToLowerInvariant());
        string file = Path.Combine(folder,"mesh.glb");
        var detail = (ComboBoxItem)Find<ComboBox>("Detail").SelectedItem;
        cancelled = false;
        ClearResult();
        SetBusy(true);
        status.Text = "Preparing the image…";
        bool created = false, complete = false;
        try {
            if (!File.Exists(engine)) throw new FileNotFoundException("Run build-native.ps1 first to install the CPU engine.");
            if (!File.Exists(manifest) || !File.ReadLines(manifest).Contains("fixture=0"))
                throw new FileNotFoundException("The pretrained ONNX model is missing. See README-lowmem.md for conversion steps.");
            Directory.CreateDirectory(folder);
            created = true;
            // Relative ASCII paths keep Unicode filenames out of the native narrow argv interface.
            File.Copy(source, Path.Combine(root,input));
            string arguments = input + " --keep-background --resolution " + detail.Tag + " --output " + Path.Combine(relative,"mesh.glb");
            var start = new ProcessStartInfo(engine,arguments) { WorkingDirectory = root, UseShellExecute = false,
                CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
            worker = Process.Start(start);
            var errors = worker.StandardError.ReadToEndAsync();
            string line;
            while ((line = await worker.StandardOutput.ReadLineAsync()) != null) Stage(line);
            await Task.Run(() => worker.WaitForExit());
            string error = await errors;
            if (cancelled) { status.Text = "Generation cancelled."; return; }
            if (worker.ExitCode != 0 || !File.Exists(file)) throw new InvalidOperationException(
                String.IsNullOrWhiteSpace(error) ? "Generation failed. Check the model and runtime files." : error.Trim());
            var report = new JavaScriptSerializer().Deserialize<Report>(File.ReadAllText(Path.ChangeExtension(file,".json")));
            if (report.fixture || report.faces < 1) throw new InvalidDataException("Expected a pretrained reconstruction.");
            complete = true;
            result = file;
            progress.Value = 100;
            Button("Save").IsEnabled = Button("Blender").IsEnabled = true;
            status.Text = String.Format("Saved colored GLB  ·  {0:N0} vertices  ·  {1:N0} triangles", report.vertices, report.faces);
            preview.Show(file);
            Find<StackPanel>("Empty").Visibility = Visibility.Collapsed;
            Find<Border>("Hint").Visibility = Visibility.Visible;
            Button("Reset").IsEnabled = true;
        } catch (Exception e) {
            status.Text = (complete ? "GLB saved. Preview unavailable: " : "Generation failed: ") + e.GetBaseException().Message;
        } finally {
            if (worker != null) { worker.Dispose(); worker = null; }
            if (created) {
                try {
                    File.Delete(Path.Combine(root,input));
                    if (!complete) {
                        File.Delete(file);
                        File.Delete(Path.ChangeExtension(file,".json"));
                        Directory.Delete(folder);
                    }
                } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
            if (!complete) progress.Value = 0;
            SetBusy(false);
            if (closing) window.Close();
        }
    }

    void OpenFolder()
    {
        Directory.CreateDirectory(Output);
        Process.Start("explorer.exe", result == null ? "\"" + Output + "\"" : "/select,\"" + result + "\"");
    }

    void Save()
    {
        var dialog = new SaveFileDialog { FileName = Path.GetFileNameWithoutExtension(source) + ".glb",
            Filter = "Binary glTF model|*.glb", DefaultExt = ".glb", OverwritePrompt = true };
        if (dialog.ShowDialog(window) == true && !String.Equals(dialog.FileName,result,StringComparison.OrdinalIgnoreCase))
            File.Copy(result, dialog.FileName, true);
    }

    void OpenBlender()
    {
        string baseDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Blender Foundation");
        string blender = Directory.Exists(baseDir) ? Directory.GetDirectories(baseDir,"Blender *").OrderByDescending(d => d)
            .Select(d => Path.Combine(d,"blender.exe")).FirstOrDefault(File.Exists) : null;
        if (blender == null) {
            var dialog = new OpenFileDialog { Filter = "Blender|blender.exe", Title = "Locate Blender" };
            if (dialog.ShowDialog(window) != true) return;
            blender = dialog.FileName;
        }
        const string script = "import bpy,sys; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=sys.argv[-1]); [setattr(a.spaces.active.shading,'color_type','VERTEX') for a in bpy.context.screen.areas if a.type=='VIEW_3D']";
        Process.Start(new ProcessStartInfo(blender,"--factory-startup --python-expr \"" + script + "\" -- \"" + result + "\"") { UseShellExecute = false });
    }
}
