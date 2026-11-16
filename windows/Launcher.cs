using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    private static void Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "python", "pythonw.exe");
        try
        {
            if (!File.Exists(python))
                throw new FileNotFoundException("Python runtime was not found. Extract the complete TransiroYT package before launching.");
            var start = new ProcessStartInfo(python, "-B -m windows");
            start.WorkingDirectory = root;
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            start.EnvironmentVariables["TRANSIROYT_RESOURCE_ROOT"] = root.TrimEnd(Path.DirectorySeparatorChar);
            start.EnvironmentVariables["PYTHONPATH"] = root + Path.PathSeparator + Path.Combine(root, "backend");
            start.EnvironmentVariables["PYTHONUTF8"] = "1";
            start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            Process.Start(start);
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "TransiroYT", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
