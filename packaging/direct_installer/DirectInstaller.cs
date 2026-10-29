// Install-Layered-Human-Windows.exe: the program new Windows users download from the website.
//
// It installs the newest stable Layered Human directly from Cloudflare, with no seed installer and no overlay. It
// reads the live channel (updates/channels/stable.json), the release catalog and manifest it points to (each checked
// against the SHA-256 named by the one before), then downloads every file's 4 MiB chunks with HTTP range requests
// from the immutable update packs the app's own updater uses. Every chunk and every file is checked against its
// SHA-256. Files are written to "<destination>.partial" and the folder is renamed into place only once all of them
// pass, so a stopped install never leaves a half-copied application. Run again after a stop, it keeps verified files.
//
// After the files pass it writes the two update manifests the app reads, marks the legacy-named copies hidden,
// copies itself in as the uninstaller, creates Start-menu and desktop shortcuts and the Apps-list entry, and opens
// the app. Study data (%LOCALAPPDATA%\AnatomyExplorer) is never read or changed, also not by the uninstaller.
//
// C# 5 and ASCII only, so the .NET Framework compiler that ships with Windows builds it.
//
// Options: --dir DIR (destination), --no-register (no shortcuts, Apps entry or launch: for tests),
// --status FILE (no windows; the outcome is written to FILE), --channel URL (another channel pointer, for tests),
// --uninstall (remove the installation this copy sits in).
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Install Layered Human")]
[assembly: AssemblyProduct("Layered Human")]
[assembly: AssemblyCompany("Ethan Prince")]
[assembly: AssemblyVersion("1.0.0.0")]

// Something the person can act on; the message is shown as it is.
class Problem : Exception
{
    public Problem(string message) : base(message) { }
}

class FileEntry
{
    public string Path;
    public long Size;
    public string Sha256;
    public string[] Chunks;
}

class Blob
{
    public string Pack;
    public long Offset;
    public int Size;
    public int RawSize;
}

class Release
{
    public string Version;
    public string Tag;
    public string ManifestJson;
    public string LegacyManifestJson;
    public List<FileEntry> Files = new List<FileEntry>();
    public Dictionary<string, Blob> Blobs = new Dictionary<string, Blob>();
    public Dictionary<string, string> PackUrls = new Dictionary<string, string>();
    public long TotalBytes;
}

static class Program
{
    public const string AppName = "Layered Human";
    public const string Title = "Install Layered Human";
    public const string Origin = "https://downloads.layeredhuman.com";
    public const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\LayeredHuman";
    public const string LegacyUninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\{BF742270-7363-48E6-81D2-B588178D84A6}_is1";
    public const string UninstallerName = "Uninstall Layered Human.exe";
    public const string PublicManifest = "LayeredHuman-Windows-update.json";
    public const string LegacyManifest = "AnatomyExplorer-Windows-update.json";

    [STAThread]
    static int Main(string[] args)
    {
        string destination = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                          "Programs", AppName);
        string status = null, channel = Origin + "/updates/channels/stable.json";
        bool register = true, uninstall = false;
        string uninstallFrom = null;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--dir" && i + 1 < args.Length) destination = Path.GetFullPath(args[++i]);
            else if (args[i] == "--status" && i + 1 < args.Length) status = args[++i];
            else if (args[i] == "--channel" && i + 1 < args.Length) channel = args[++i];
            else if (args[i] == "--no-register") register = false;
            else if (args[i] == "--uninstall") uninstall = true;
            else if (args[i] == "--uninstall-from" && i + 1 < args.Length) uninstallFrom = args[++i];
        }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        if (uninstall || uninstallFrom != null) return Uninstaller.Run(uninstallFrom, status != null);

        bool first;
        using (Mutex running = new Mutex(true, "Local\\LayeredHuman-install", out first))
        {
            if (!first)
            {
                Report(status, "failed|already running", AppName + " is already being installed in another window.");
                return 3;
            }
            // Cloudflare accepts only TLS 1.2 or newer, which a .NET 4 program does not offer unless asked to.
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            ServicePointManager.DefaultConnectionLimit = 16;
            if (register && status == null && !ConfirmFreshInstall(destination)) return 0;
            if (status != null)
            {
                try
                {
                    Installer installer = new Installer(destination, channel, register, () => false, (a, b, c) => { });
                    installer.Run();
                    File.WriteAllText(status, "installed|" + installer.InstalledVersion);
                    return 0;
                }
                catch (Exception error)
                {
                    File.WriteAllText(status, "failed|" + error.Message);
                    return 1;
                }
            }
            InstallerForm form = new InstallerForm(destination, channel, register);
            Application.Run(form);
            return form.Result;
        }
    }

    static void Report(string status, string line, string message)
    {
        if (status != null) File.WriteAllText(status, line);
        else MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Information);
    }

    public static string RegisteredLocation(string key)
    {
        foreach (RegistryHive hive in new[] { RegistryHive.CurrentUser, RegistryHive.LocalMachine })
            foreach (RegistryView view in new[] { RegistryView.Registry64, RegistryView.Registry32 })
                using (RegistryKey root = RegistryKey.OpenBaseKey(hive, view))
                using (RegistryKey found = root.OpenSubKey(key))
                    if (found != null)
                    {
                        object location = found.GetValue("InstallLocation");
                        return location as string ?? "";
                    }
        return null;
    }

    // Layered Human updates itself, so a second copy is never needed. Offer to open the existing one instead.
    static bool ConfirmFreshInstall(string destination)
    {
        string current = RegisteredLocation(UninstallKey) ?? RegisteredLocation(LegacyUninstallKey);
        if (current == null) return true;
        string exe = Path.Combine(current, "LayeredHuman.exe");
        if (!File.Exists(exe)) exe = Path.Combine(current, "AnatomyExplorer.exe");
        DialogResult answer = MessageBox.Show(
            AppName + " is already installed on this PC, and it keeps itself up to date.\n\n" +
            "Yes: open it now.\nNo: install a fresh copy anyway.\nCancel: do nothing.",
            Title, MessageBoxButtons.YesNoCancel, MessageBoxIcon.Information);
        if (answer == DialogResult.Yes)
        {
            if (File.Exists(exe)) Process.Start(new ProcessStartInfo(exe) { UseShellExecute = true, WorkingDirectory = current });
            return false;
        }
        return answer == DialogResult.No;
    }
}

delegate void Progress(long done, long total, string note);

class Installer
{
    const int ChunkSize = 4 * 1024 * 1024;
    const int Workers = 8;
    static readonly Regex Hash = new Regex("^[0-9a-f]{64}$");
    static readonly Regex Version = new Regex(@"^[0-9]+\.[0-9]+\.[0-9]+$");
    static readonly Regex PackName = new Regex(@"^AnatomyExplorer-Windows-pack-[0-9]{4}\.bin$");

    readonly string destination, partial, channelUrl;
    readonly bool register;
    readonly Func<bool> cancelled;
    readonly Progress progress;
    public string InstalledVersion;

    public Installer(string destination, string channelUrl, bool register, Func<bool> cancelled, Progress progress)
    {
        this.destination = Path.GetFullPath(destination).TrimEnd(Path.DirectorySeparatorChar);
        partial = this.destination + ".partial";
        this.channelUrl = channelUrl;
        this.register = register;
        this.cancelled = cancelled;
        this.progress = progress;
    }

    public void Run()
    {
        progress(0, 0, "Finding the newest version...");
        Release release = Fetch();
        InstalledVersion = release.Version;
        if (Directory.Exists(destination))
        {
            if (!File.Exists(Path.Combine(destination, Program.PublicManifest)) &&
                !File.Exists(Path.Combine(destination, Program.LegacyManifest)))
                throw new Problem("The folder " + destination + " already exists and is not a Layered Human installation. Move or delete it, then run this installer again.");
            Uninstaller.RequireClosed(destination);
        }
        CheckSpace(release);
        Directory.CreateDirectory(partial);
        Download(release);
        Finish(release);
        if (register) Register(release);
    }

    // ---- release metadata -------------------------------------------------------------------------------------

    static JavaScriptSerializer Json()
    {
        JavaScriptSerializer json = new JavaScriptSerializer();
        json.MaxJsonLength = int.MaxValue;
        json.RecursionLimit = 64;
        return json;
    }

    static Dictionary<string, object> Object(object value, string what)
    {
        Dictionary<string, object> result = value as Dictionary<string, object>;
        if (result == null) throw new Problem("The download information is damaged (" + what + "). Try again later.");
        return result;
    }

    static string Text(Dictionary<string, object> map, string key)
    {
        object value;
        if (!map.TryGetValue(key, out value) || !(value is string)) throw new Problem("The download information is damaged (" + key + "). Try again later.");
        return (string)value;
    }

    static long Number(Dictionary<string, object> map, string key)
    {
        object value;
        if (!map.TryGetValue(key, out value) || !(value is int || value is long || value is decimal))
            throw new Problem("The download information is damaged (" + key + "). Try again later.");
        decimal number = Convert.ToDecimal(value);
        if (number < 0 || number != decimal.Truncate(number) || number > long.MaxValue) throw new Problem("The download information is damaged (" + key + ").");
        return (long)number;
    }

    void Descriptor(Dictionary<string, object> map, out string sha, out long size, long maximum)
    {
        sha = Text(map, "sha256");
        size = Number(map, "size");
        if (!Hash.IsMatch(sha) || size <= 0 || size > maximum) throw new Problem("The download information is damaged (descriptor).");
    }

    byte[] Checked(string url, string sha, long size)
    {
        byte[] data = Http.Get(url, size, cancelled);
        if (data.LongLength != size || Hex(Sha(data)) != sha) throw new Problem("The download information did not pass its checksum. Try again later.");
        return data;
    }

    Release Fetch()
    {
        JavaScriptSerializer json = Json();
        Dictionary<string, object> channel = Object(json.DeserializeObject(Encoding.UTF8.GetString(Http.Get(channelUrl, 1 << 20, cancelled))), "channel");
        Release release = new Release();
        release.Version = Text(channel, "version");
        release.Tag = Text(channel, "release_tag");
        if (Number(channel, "schema") != 1 || Text(channel, "channel") != "stable" || !Version.IsMatch(release.Version)
            || release.Tag != "v" + release.Version)
            throw new Problem("This installer is too old for the current release. Download it again from layeredhuman.com.");
        Dictionary<string, object> platforms = Object(channel["platforms"], "platforms");
        if (!platforms.ContainsKey("windows-x64")) throw new Problem("There is no Windows release right now. Try again later.");
        string sha; long size;
        Descriptor(Object(platforms["windows-x64"], "platform"), out sha, out size, 16 << 20);
        // A Windows release can be published for fresh installs before the shared channel moves (the channel names
        // one version for both platforms). Install whichever is newer; a stale or missing pointer changes nothing.
        byte[] pointerRaw = Http.Get(Program.Origin + "/updates/installs/windows-x64.json", 1 << 16, cancelled, true);
        if (pointerRaw != null)
        {
            try
            {
                Dictionary<string, object> pointer = Object(json.DeserializeObject(Encoding.UTF8.GetString(pointerRaw)), "install pointer");
                string version = Text(pointer, "version"), tag = Text(pointer, "release_tag"), pointerSha; long pointerSize;
                Descriptor(Object(pointer["catalog"], "catalog"), out pointerSha, out pointerSize, 16 << 20);
                if (Number(pointer, "schema") == 1 && Text(pointer, "platform") == "windows-x64" && Text(pointer, "channel") == "stable"
                    && Version.IsMatch(version) && tag == "v" + version && Newer(version, release.Version))
                {
                    release.Version = version;
                    release.Tag = tag;
                    sha = pointerSha;
                    size = pointerSize;
                }
            }
            catch (Problem) { }
            catch (KeyNotFoundException) { }
        }
        string prefix = Program.Origin + "/updates/releases/" + release.Tag + "/windows-x64/";

        Dictionary<string, object> catalog = Object(json.DeserializeObject(Encoding.UTF8.GetString(Checked(prefix + sha + ".json", sha, size))), "catalog");
        if (Number(catalog, "schema") != 1 || Text(catalog, "platform") != "windows-x64" || Text(catalog, "version") != release.Version
            || Text(catalog, "release_tag") != release.Tag || Text(catalog, "channel") != "stable")
            throw new Problem("The release information does not match. Try again later.");
        Descriptor(Object(catalog["manifest"], "manifest"), out sha, out size, 16 << 20);
        Dictionary<string, object> catalogPacks = Object(catalog["packs"], "packs");

        byte[] raw = Checked(prefix + sha + ".json", sha, size);
        release.ManifestJson = Encoding.UTF8.GetString(raw);
        Dictionary<string, object> manifest = Object(json.DeserializeObject(release.ManifestJson), "file list");
        if (Number(manifest, "schema") != 1 || Number(manifest, "launcher") != 1 || Text(manifest, "platform") != "windows-x64"
            || Text(manifest, "version") != release.Version || Text(manifest, "release_tag") != release.Tag)
            throw new Problem("The file list does not match the release. Try again later.");
        Dictionary<string, object> packs = Object(manifest["packs"], "packs");
        if (packs.Count != catalogPacks.Count) throw new Problem("The file list and its catalog differ.");
        foreach (KeyValuePair<string, object> pack in packs)
        {
            string packSha; long packSize;
            if (!PackName.IsMatch(pack.Key) || !catalogPacks.ContainsKey(pack.Key)) throw new Problem("The file list names an unknown pack.");
            Descriptor(Object(catalogPacks[pack.Key], "pack"), out packSha, out packSize, 80L << 20);
            if (packSize != Convert.ToInt64(pack.Value)) throw new Problem("The file list and its catalog differ.");
            release.PackUrls[pack.Key] = Program.Origin + "/updates/packs/" + packSha + ".bin";
        }
        foreach (KeyValuePair<string, object> item in Object(manifest["blobs"], "chunks"))
        {
            Dictionary<string, object> map = Object(item.Value, "chunk");
            Blob blob = new Blob();
            blob.Pack = Text(map, "pack");
            blob.Offset = Number(map, "offset");
            blob.Size = (int)Number(map, "size");
            blob.RawSize = (int)Number(map, "raw_size");
            if (!Hash.IsMatch(item.Key) || !packs.ContainsKey(blob.Pack) || blob.RawSize <= 0 || blob.RawSize > ChunkSize
                || blob.Size <= 0 || blob.Size > ChunkSize + 65536 || blob.Offset + blob.Size > Convert.ToInt64(packs[blob.Pack]))
                throw new Problem("The file list has a damaged chunk entry.");
            release.Blobs[item.Key] = blob;
        }
        HashSet<string> names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        ArrayList legacyFiles = new ArrayList();
        object[] files = manifest["files"] as object[];
        if (files == null || files.Length == 0) throw new Problem("The file list is empty.");
        foreach (object value in files)
        {
            Dictionary<string, object> map = Object(value, "file");
            FileEntry entry = new FileEntry();
            entry.Path = SafePath(Text(map, "path"));
            entry.Size = Number(map, "size");
            entry.Sha256 = Text(map, "sha256");
            object[] chunks = map.ContainsKey("chunks") ? map["chunks"] as object[] : null;
            if (!Hash.IsMatch(entry.Sha256) || chunks == null || !names.Add(entry.Path)) throw new Problem("The file list has a damaged file entry.");
            entry.Chunks = new string[chunks.Length];
            long total = 0;
            for (int i = 0; i < chunks.Length; i++)
            {
                string digest = chunks[i] as string;
                if (digest == null || !release.Blobs.ContainsKey(digest)) throw new Problem("The file list is missing a chunk.");
                entry.Chunks[i] = digest;
                total += release.Blobs[digest].RawSize;
            }
            if (total != entry.Size) throw new Problem("The file list has inconsistent sizes.");
            release.Files.Add(entry);
            release.TotalBytes += entry.Size;
            if (entry.Path != "LayeredHuman.exe") legacyFiles.Add(value);
        }
        foreach (string required in new[] { "LayeredHuman.exe", "AnatomyExplorer.exe", "_internal/VERSION" })
            if (!names.Contains(required)) throw new Problem("The release is incomplete. Try again later.");
        if (manifest.ContainsKey("symlinks") && manifest["symlinks"] is object[] && ((object[])manifest["symlinks"]).Length > 0)
            throw new Problem("The release contains links, which Windows installs do not use.");
        // Old launchers read a legacy file list without the public executable name.
        Dictionary<string, object> legacy = new Dictionary<string, object>(manifest);
        legacy["files"] = legacyFiles;
        release.LegacyManifestJson = json.Serialize(legacy);
        return release;
    }

    static bool Newer(string a, string b)
    {
        string[] x = a.Split('.'), y = b.Split('.');
        for (int i = 0; i < 3; i++)
        {
            long p = long.Parse(x[i]), q = long.Parse(y[i]);
            if (p != q) return p > q;
        }
        return false;
    }

    static string SafePath(string name)
    {
        if (string.IsNullOrEmpty(name) || name.Length > 240 || name.StartsWith("/") || name.Contains("\\") || name.Contains(":"))
            throw new Problem("The file list has an unsafe path.");
        foreach (string part in name.Split('/'))
            if (part.Length == 0 || part == "." || part == ".." || part.EndsWith(".") || part.EndsWith(" ") || part.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
                throw new Problem("The file list has an unsafe path.");
        return name;
    }

    string Target(string root, string name)
    {
        string path = Path.GetFullPath(Path.Combine(root, name.Replace('/', Path.DirectorySeparatorChar)));
        if (!path.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) throw new Problem("The file list has an unsafe path.");
        return path;
    }

    void CheckSpace(Release release)
    {
        string drive = Path.GetPathRoot(destination);
        long free = new DriveInfo(drive).AvailableFreeSpace;
        long need = release.TotalBytes + (512L << 20);
        if (free < need)
            throw new Problem(string.Format("Layered Human needs {0:0.0} GB of free space on {1}, and {2:0.0} GB is free. Free some space, then run this installer again.",
                                            need / 1e9, drive, free / 1e9));
    }

    // ---- download ---------------------------------------------------------------------------------------------

    void Download(Release release)
    {
        // Keep files a previous run already finished: their sizes and hashes are checked again here.
        string done = Path.Combine(partial, ".verified");
        HashSet<string> verified = new HashSet<string>(StringComparer.Ordinal);
        if (File.Exists(done))
            foreach (string line in File.ReadAllLines(done)) verified.Add(line);
        List<FileEntry> todo = new List<FileEntry>();
        long finished = 0;
        foreach (FileEntry entry in release.Files)
        {
            string path = Target(partial, entry.Path);
            if (verified.Contains(entry.Path + "\t" + entry.Sha256) && File.Exists(path) && new FileInfo(path).Length == entry.Size)
                finished += entry.Size;
            else todo.Add(entry);
        }
        todo.Sort((a, b) => b.Size.CompareTo(a.Size));
        long[] progressBytes = { finished };
        int next = -1;
        Exception failure = null;
        object gate = new object();
        using (StreamWriter log = new StreamWriter(done, true, Encoding.ASCII))
        {
            Thread[] threads = new Thread[Workers];
            for (int t = 0; t < Workers; t++)
            {
                threads[t] = new Thread(() =>
                {
                    try
                    {
                        for (int index; (index = Interlocked.Increment(ref next)) < todo.Count;)
                        {
                            lock (gate) if (failure != null) return;
                            FileEntry entry = todo[index];
                            WriteFile(release, entry, Target(partial, entry.Path), delegate(long bytes)
                            {
                                long now = Interlocked.Add(ref progressBytes[0], bytes);
                                progress(now, release.TotalBytes, null);
                            });
                            lock (gate) { log.WriteLine(entry.Path + "\t" + entry.Sha256); log.Flush(); }
                        }
                    }
                    catch (Exception error) { lock (gate) if (failure == null) failure = error; }
                });
                threads[t].IsBackground = true;
                threads[t].Start();
            }
            foreach (Thread thread in threads) thread.Join();
        }
        if (failure != null)
        {
            if (failure is Problem) throw failure;
            throw new Problem("The download stopped: " + failure.Message + "\n\nRun the installer again to carry on where it left off.");
        }
    }

    void WriteFile(Release release, FileEntry entry, string path, Action<long> advanced)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        string temporary = path + ".download";
        using (SHA256 whole = SHA256.Create())
        {
            using (FileStream output = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
            {
                foreach (string digest in entry.Chunks)
                {
                    if (cancelled()) throw new Problem("Installation was cancelled. Run the installer again to carry on.");
                    Blob blob = release.Blobs[digest];
                    byte[] data = Chunk(release, blob, digest);
                    output.Write(data, 0, data.Length);
                    whole.TransformBlock(data, 0, data.Length, null, 0);
                    advanced(data.Length);
                }
                output.Flush(true);
            }
            whole.TransformFinalBlock(new byte[0], 0, 0);
            if (new FileInfo(temporary).Length != entry.Size || Hex(whole.Hash) != entry.Sha256)
                throw new Problem("A downloaded file failed its checksum: " + entry.Path + ". Run the installer again.");
        }
        if (File.Exists(path)) File.Delete(path);
        File.Move(temporary, path);
    }

    byte[] Chunk(Release release, Blob blob, string digest)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                byte[] packed = Http.Range(release.PackUrls[blob.Pack], blob.Offset, blob.Size, cancelled);
                byte[] data = new byte[blob.RawSize];
                using (GZipStream gzip = new GZipStream(new MemoryStream(packed), CompressionMode.Decompress))
                {
                    int read = 0, count;
                    while (read < data.Length && (count = gzip.Read(data, read, data.Length - read)) > 0) read += count;
                    if (read != data.Length || gzip.ReadByte() != -1) throw new InvalidDataException("chunk size differs");
                }
                if (Hex(Sha(data)) != digest) throw new InvalidDataException("chunk checksum differs");
                return data;
            }
            catch (Problem) { throw; }
            catch (Exception error)
            {
                if (attempt >= 6) throw new Problem("The download kept failing (" + error.Message + "). Check the internet connection, then run the installer again; it carries on where it left off.");
                Thread.Sleep(1000 * attempt * attempt);
            }
        }
    }

    // ---- finish -----------------------------------------------------------------------------------------------

    void Finish(Release release)
    {
        progress(release.TotalBytes, release.TotalBytes, "Checking the installation...");
        HashSet<string> expected = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (FileEntry entry in release.Files)
        {
            string path = Target(partial, entry.Path);
            if (!File.Exists(path) || new FileInfo(path).Length != entry.Size)
                throw new Problem("Installation check failed: " + entry.Path + ". Run the installer again.");
            expected.Add(path);
        }
        // Remove anything a stopped run left behind that is not part of this release.
        foreach (string path in Directory.GetFiles(partial, "*", SearchOption.AllDirectories))
            if (!expected.Contains(path)) File.Delete(path);
        File.WriteAllText(Path.Combine(partial, Program.PublicManifest), release.ManifestJson, new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(partial, Program.LegacyManifest), release.LegacyManifestJson, new UTF8Encoding(false));
        File.Copy(Application.ExecutablePath, Path.Combine(partial, Program.UninstallerName), true);
        // The old names are kept only because earlier versions of the updater look for them.
        foreach (string name in new[] { "AnatomyExplorer.exe", Program.LegacyManifest })
        {
            string path = Path.Combine(partial, name);
            File.SetAttributes(path, File.GetAttributes(path) | FileAttributes.Hidden);
        }
        if (Directory.Exists(destination))
        {
            string old = destination + ".old";
            if (Directory.Exists(old)) Directory.Delete(old, true);
            Directory.Move(destination, old);
            Directory.Move(partial, destination);
            try { Directory.Delete(old, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        else Directory.Move(partial, destination);
    }

    void Register(Release release)
    {
        string exe = Path.Combine(destination, "LayeredHuman.exe");
        using (RegistryKey key = Registry.CurrentUser.CreateSubKey(Program.UninstallKey))
        {
            key.SetValue("DisplayName", Program.AppName);
            key.SetValue("DisplayVersion", release.Version);
            key.SetValue("Publisher", "Ethan Prince");
            key.SetValue("DisplayIcon", exe);
            key.SetValue("InstallLocation", destination);
            key.SetValue("URLInfoAbout", "https://layeredhuman.com");
            key.SetValue("InstallDate", DateTime.Now.ToString("yyyyMMdd"));
            key.SetValue("UninstallString", "\"" + Path.Combine(destination, Program.UninstallerName) + "\" --uninstall");
            key.SetValue("NoModify", 1, RegistryValueKind.DWord);
            key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
            key.SetValue("EstimatedSize", (int)Math.Min(int.MaxValue, release.TotalBytes / 1024), RegistryValueKind.DWord);
        }
        Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Program.AppName + ".lnk"), exe);
        Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Program.AppName + ".lnk"), exe);
    }

    public static void Shortcut(string link, string target)
    {
        Type type = Type.GetTypeFromProgID("WScript.Shell");
        object shell = Activator.CreateInstance(type);
        object shortcut = type.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { link });
        Type kind = shortcut.GetType();
        kind.InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { target });
        kind.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { Path.GetDirectoryName(target) });
        kind.InvokeMember("IconLocation", BindingFlags.SetProperty, null, shortcut, new object[] { target + ",0" });
        kind.InvokeMember("Description", BindingFlags.SetProperty, null, shortcut, new object[] { Program.AppName });
        kind.InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
    }

    public static byte[] Sha(byte[] data)
    {
        using (SHA256 sha = SHA256.Create()) return sha.ComputeHash(data);
    }

    public static string Hex(byte[] bytes)
    {
        StringBuilder text = new StringBuilder(bytes.Length * 2);
        foreach (byte b in bytes) text.Append(b.ToString("x2"));
        return text.ToString();
    }
}

static class Http
{
    static HttpWebRequest Request(string url)
    {
        HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url);
        request.UserAgent = "LayeredHuman-Installer/1.0";
        request.Timeout = 60000;
        request.ReadWriteTimeout = 60000;
        request.AutomaticDecompression = DecompressionMethods.None;
        request.AllowAutoRedirect = false;
        return request;
    }

    static byte[] Read(HttpWebResponse response, long limit, Func<bool> cancelled)
    {
        using (Stream input = response.GetResponseStream())
        using (MemoryStream output = new MemoryStream())
        {
            byte[] buffer = new byte[1 << 16];
            int read;
            while ((read = input.Read(buffer, 0, buffer.Length)) > 0)
            {
                if (cancelled()) throw new Problem("Installation was cancelled. Run the installer again to carry on.");
                output.Write(buffer, 0, read);
                if (output.Length > limit) throw new InvalidDataException("response too large");
            }
            return output.ToArray();
        }
    }

    public static byte[] Get(string url, long limit, Func<bool> cancelled)
    {
        return Get(url, limit, cancelled, false);
    }

    // optional: a missing object (404) or a lasting failure returns null instead of stopping the installation.
    public static byte[] Get(string url, long limit, Func<bool> cancelled, bool optional)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                HttpWebRequest request = Request(url);
                request.Headers.Add("Cache-Control", "no-cache");
                using (HttpWebResponse response = (HttpWebResponse)request.GetResponse())
                {
                    if (response.StatusCode != HttpStatusCode.OK) throw new WebException("HTTP " + (int)response.StatusCode);
                    return Read(response, limit, cancelled);
                }
            }
            catch (Problem) { throw; }
            catch (WebException error)
            {
                HttpWebResponse response = error.Response as HttpWebResponse;
                if (optional && response != null && response.StatusCode == HttpStatusCode.NotFound) return null;
                if (attempt >= 5)
                {
                    if (optional) return null;
                    throw new Problem("Could not reach downloads.layeredhuman.com (" + error.Message + "). Check the internet connection, then try again.");
                }
                Thread.Sleep(1000 * attempt * attempt);
            }
            catch (Exception error)
            {
                if (attempt >= 5 && optional) return null;
                if (attempt >= 5) throw new Problem("Could not reach downloads.layeredhuman.com (" + error.Message + "). Check the internet connection, then try again.");
                Thread.Sleep(1000 * attempt * attempt);
            }
        }
    }

    public static byte[] Range(string url, long offset, int size, Func<bool> cancelled)
    {
        HttpWebRequest request = Request(url);
        request.AddRange(offset, offset + size - 1);
        using (HttpWebResponse response = (HttpWebResponse)request.GetResponse())
        {
            if (response.StatusCode != HttpStatusCode.PartialContent) throw new WebException("range not honoured (HTTP " + (int)response.StatusCode + ")");
            byte[] data = Read(response, size, cancelled);
            if (data.Length != size) throw new InvalidDataException("short range");
            return data;
        }
    }
}

static class Uninstaller
{
    public static void RequireClosed(string folder)
    {
        foreach (string name in new[] { "LayeredHuman", "AnatomyExplorer" })
            foreach (Process process in Process.GetProcessesByName(name))
            {
                string path = null;
                try { path = process.MainModule.FileName; } catch (Exception) { }
                if (path != null && path.StartsWith(folder + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                    throw new Problem("Layered Human is open. Close it, then try again.");
            }
    }

    public static int Run(string folder, bool quiet)
    {
        string self = Application.ExecutablePath;
        if (folder == null)
        {
            // Windows cannot delete a running program, so the uninstaller runs from a temporary copy.
            folder = Path.GetDirectoryName(self);
            string copy = Path.Combine(Path.GetTempPath(), "LayeredHuman-uninstall-" + Guid.NewGuid().ToString("N") + ".exe");
            File.Copy(self, copy);
            Process.Start(new ProcessStartInfo(copy, "--uninstall-from \"" + folder + "\"" + (quiet ? " --status nul" : "")) { UseShellExecute = false });
            return 0;
        }
        folder = Path.GetFullPath(folder).TrimEnd(Path.DirectorySeparatorChar);
        try
        {
            if (!File.Exists(Path.Combine(folder, Program.PublicManifest)) || !File.Exists(Path.Combine(folder, "LayeredHuman.exe")))
                throw new Problem("This folder is not a Layered Human installation: " + folder);
            if (!quiet && MessageBox.Show("Remove Layered Human from this PC?\n\nYour notes, progress and settings are kept.",
                                          "Uninstall Layered Human", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
                return 0;
            RequireClosed(folder);
            foreach (string link in new[] {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Program.AppName + ".lnk"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Program.AppName + ".lnk") })
                if (File.Exists(link)) File.Delete(link);
            foreach (string path in Directory.GetFiles(folder, "*", SearchOption.AllDirectories))
                File.SetAttributes(path, FileAttributes.Normal);
            Directory.Delete(folder, true);
            using (RegistryKey key = Registry.CurrentUser.OpenSubKey(Program.UninstallKey))
                if (key != null && string.Equals(key.GetValue("InstallLocation") as string, folder, StringComparison.OrdinalIgnoreCase))
                {
                    key.Close();
                    Registry.CurrentUser.DeleteSubKeyTree(Program.UninstallKey, false);
                }
            if (!quiet) MessageBox.Show("Layered Human was removed.", "Uninstall Layered Human", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return 0;
        }
        catch (Exception error)
        {
            if (!quiet) MessageBox.Show(error.Message, "Uninstall Layered Human", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return 1;
        }
        finally
        {
            // Delete this temporary copy once it has exited.
            Process.Start(new ProcessStartInfo("cmd.exe", "/c ping -n 3 127.0.0.1 >nul & del /f /q \"" + self + "\"")
                          { UseShellExecute = false, CreateNoWindow = true });
        }
    }
}

class InstallerForm : Form
{
    readonly Label status = new Label();
    readonly ProgressBar bar = new ProgressBar();
    readonly Button action = new Button();
    readonly string destination, channel;
    readonly bool register;
    volatile bool cancel;
    bool finished;
    public int Result = 1;
    DateTime started;
    long startBytes = -1;

    public InstallerForm(string destination, string channel, bool register)
    {
        this.destination = destination;
        this.channel = channel;
        this.register = register;
        Text = Program.Title;
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch (Exception) { }
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(480, 150);
        Font = SystemFonts.MessageBoxFont;
        status.SetBounds(20, 20, 440, 44);
        status.Text = "Preparing...";
        bar.SetBounds(20, 70, 440, 22);
        bar.Maximum = 1000;
        action.SetBounds(360, 106, 100, 30);
        action.Text = "Cancel";
        action.Click += delegate
        {
            if (finished) Close();
            else { cancel = true; action.Enabled = false; status.Text = "Stopping..."; }
        };
        Controls.AddRange(new Control[] { status, bar, action });
        FormClosing += delegate(object sender, FormClosingEventArgs e)
        {
            if (!finished) { cancel = true; e.Cancel = true; action.Enabled = false; status.Text = "Stopping..."; }
        };
        Shown += delegate { Start(); };
    }

    void Start()
    {
        Thread worker = new Thread(() =>
        {
            Installer installer = new Installer(destination, channel, register, () => cancel, ReportProgress);
            string message;
            bool ok = false;
            try
            {
                installer.Run();
                ok = true;
                message = "Layered Human " + installer.InstalledVersion + " is installed.";
            }
            catch (Exception error) { message = error.Message; }
            BeginInvoke((Action)delegate { Done(ok, message); });
        });
        worker.IsBackground = true;
        worker.Start();
    }

    void ReportProgress(long done, long total, string note)
    {
        BeginInvoke((Action)delegate
        {
            if (note != null) { status.Text = note; return; }
            if (total <= 0) return;
            if (startBytes < 0) { startBytes = done; started = DateTime.UtcNow; }
            bar.Value = (int)Math.Min(1000, done * 1000 / total);
            double seconds = (DateTime.UtcNow - started).TotalSeconds;
            double rate = seconds > 3 ? (done - startBytes) / seconds : 0;
            string left = rate > 0 ? string.Format(", about {0} left", TimeLeft((total - done) / rate)) : "";
            status.Text = string.Format("Downloading Layered Human: {0:0.00} of {1:0.00} GB{2}", done / 1e9, total / 1e9, left);
        });
    }

    static string TimeLeft(double seconds)
    {
        if (seconds < 90) return "a minute";
        if (seconds < 3600) return Math.Ceiling(seconds / 60) + " minutes";
        return string.Format("{0:0.0} hours", seconds / 3600);
    }

    void Done(bool ok, string message)
    {
        finished = true;
        action.Enabled = true;
        action.Text = "Close";
        status.Text = message;
        if (ok)
        {
            bar.Value = 1000;
            Result = 0;
            if (register)
            {
                string exe = Path.Combine(destination, "LayeredHuman.exe");
                try { Process.Start(new ProcessStartInfo(exe) { UseShellExecute = true, WorkingDirectory = destination }); }
                catch (Exception) { }
                Close();
            }
        }
        else MessageBox.Show(this, message, Program.Title, MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }
}
